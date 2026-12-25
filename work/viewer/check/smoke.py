import os
from pathlib import Path
import tempfile
from playwright.sync_api import sync_playwright

out = Path(__file__).resolve().parent
tempfile.tempdir = str(out)
url = (out / 'sample.html').as_uri()
with sync_playwright() as playwright:
    with tempfile.TemporaryDirectory(dir=out) as profile:
        browser = playwright.chromium.launch_persistent_context(
            user_data_dir=profile, headless=True,
            executable_path='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
            args=['--disable-background-networking', '--disable-crash-reporter', '--no-first-run',
                '--host-resolver-rules=MAP * ~NOTFOUND', '--enable-unsafe-swiftshader'],
            env={**os.environ, 'TMPDIR': str(out)},
            offline=True, has_touch=True, viewport={'width':1100, 'height':780})
        page = browser.pages[0]
        errors = []
        requests = []
        page.on('pageerror', lambda err: errors.append(str(err)))
        page.on('request', lambda item: requests.append(item.url[:65]))
        page.on('console', lambda msg: print('console', msg.type, msg.text[:400]))
        page.goto(url)
        page.wait_for_timeout(500)
        print('status',page.locator('body').inner_text()[:120])
        print('requests', requests)
        print('errors', errors)
        page.wait_for_selector('nav',timeout=12000)
        page.wait_for_timeout(300)

        def capture(name):
            page.wait_for_timeout(750)
            return page.screenshot(path=out / (name + '.png'))

        start = capture('whole')
        page.mouse.move(460, 290)
        page.mouse.down()
        page.mouse.move(710, 390, steps=8)
        page.mouse.up()
        page.mouse.wheel(0, -250)
        assert capture('drag') != start
        page.locator('#face').tap()
        assert page.locator('#face').get_attribute('aria-pressed') == 'true'
        face = capture('face')
        assert face != start
        page.locator('#body').click()
        assert page.locator('#body').get_attribute('aria-pressed') == 'true'
        full = capture('restored')
        assert full != face
        page.locator('#reset').click()
        reset = capture('reset')
        print('reset matched exact initial pixels:', reset == start)
        page.set_viewport_size({'width':390, 'height':844})
        mobile = capture('mobile')
        client = browser.new_cdp_session(page)
        def touch(event, coords):
            client.send('Input.dispatchTouchEvent', {
                'type':event,
                'touchPoints':[dict(x=x, y=y, id=i+1) for i,(x,y) in enumerate(coords)],
            })
        touch('touchStart', [(100,340)])
        for x in range(110,230,20):
            touch('touchMove', [(x,340)])
        touch('touchEnd', [])
        touch('touchStart', [(140,335), (250,335)])
        for shift in range(10,70,10):
            touch('touchMove', [(140-shift,335), (250+shift,335)])
        touch('touchEnd', [])
        assert capture('touch') != mobile
        page.emulate_media(reduced_motion='reduce')
        page.locator('#face').tap()
        capture('portrait')
        page.set_viewport_size({'width':780, 'height':360})
        page.locator('#reset').tap()
        capture('small')
        page.add_init_script('Uint8Array.fromBase64=undefined')
        page.reload()
        page.wait_for_selector('nav', timeout=12000)
        page.locator('canvas').focus()
        page.keyboard.press('ArrowLeft')
        page.keyboard.press('-')
        page.wait_for_timeout(300)
        print('no external requests:', all(r.startswith(('blob:', 'file:', 'data:')) for r in requests))
        print('errors:', errors)
        browser.close()
