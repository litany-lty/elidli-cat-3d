from pathlib import Path
import os,sys,tempfile
from playwright.sync_api import sync_playwright

folder=Path(__file__).resolve().parent/'motion'
folder.mkdir(exist_ok=True)
location=Path(sys.argv[1]).resolve()
with sync_playwright() as p, tempfile.TemporaryDirectory(dir=folder) as profile:
    browser=p.chromium.launch_persistent_context(user_data_dir=profile,
        headless=True,executable_path='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
        args=['--disable-background-networking','--host-resolver-rules=MAP * ~NOTFOUND','--no-first-run','--disable-crash-reporter','--enable-unsafe-swiftshader'],
        env={**os.environ,'TMPDIR':str(folder)},offline=True,has_touch=True,
        reduced_motion='no-preference',viewport={'width':1190,'height':878})
    page=browser.pages[0]
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('console',lambda msg: print(msg.type,msg.text[:200],flush=True))
    page.on('request',lambda req:print('load',req.url[:85],flush=True))
    page.goto(location.as_uri(),timeout=45000)
    page.wait_for_selector('nav',timeout=35000)
    def snap(name):
        page.wait_for_timeout(1650)
        im=page.screenshot(path=folder/(name+'.png'),timeout=45000)
        print(name,len(im),errors,flush=True)
        return im
    base=snap('portrait')
    page.locator('#body').click()
    face=snap('whole')
    assert base!=face
    page.locator('#side').click()
    side=snap('profile')
    assert side!=face and side!=base
    assert page.locator('#side').get_attribute('aria-pressed')=='true'
    page.locator('#body').click()
    assert page.locator('#body').get_attribute('aria-pressed')=='true'
    page.locator('#reset').click()
    reset=snap('reset')
    print('restored',base==reset,flush=True)
    assert base==reset
    if 'test' in sys.argv:
        page.mouse.move(470,278)
        page.mouse.down()
        page.mouse.move(822,370,steps=4)
        page.mouse.up()
        page.mouse.wheel(0,-130)
        moved=snap('orbit')
        assert moved!=base
        page.set_viewport_size({'width':390,'height':828})
        page.locator('#reset').tap()
        mobile=snap('mobile_face')
        page.locator('#body').tap()
        closeup=snap('mobile')
        assert mobile!=closeup
        page.locator('#side').tap()
        profile=snap('mobile_side')
        assert profile!=mobile and profile!=closeup
    browser.close()
    assert not errors,errors
