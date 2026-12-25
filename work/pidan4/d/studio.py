"""Assemble the portrait, including a native, editable groom in Blender."""
import bpy, sys, os, math
import numpy as np
from mathutils import Matrix, Vector, Euler
from pathlib import Path
from math import sin,cos,radians
BASE=Path(__file__).resolve().parent
args=sys.argv[sys.argv.index('--')+1:]
root=BASE/args[0]
view=args[1]
samples=int(args[2])
size=int(args[3])
groom='bare' not in args
output=BASE.parents[1]/'outputs'
sc=bpy.context.scene
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene
sc.render.engine='CYCLES'
if 'metal' in args:
    devices=bpy.context.preferences.addons['cycles'].preferences
    devices.compute_device_type='METAL'
    for d in devices.get_devices_for_type('METAL'):
        d.use=d.type=='METAL'
    sc.cycles.device='GPU'
sc.render.image_settings.file_format='PNG'
sc.render.image_settings.color_mode='RGB'
sc.render.image_settings.color_depth='8'
sc.render.resolution_percentage=100
sc.render.film_transparent=False
sc.render.use_persistent_data=True
sc.render.use_file_extension=True
sc.unit_settings.system='METRIC'
sc.unit_settings.length_unit='CENTIMETERS'
sc.cycles.samples=samples
sc.cycles.use_denoising='nodenoise' not in args
sc.cycles.use_adaptive_sampling=True
sc.cycles.adaptive_threshold=.027
sc.cycles.adaptive_min_samples=min(samples,8)
sc.cycles.max_bounces=3
sc.cycles.diffuse_bounces=1
sc.cycles.glossy_bounces=2
sc.cycles.sample_clamp_indirect=3.8
sc.cycles.seed=29
sc.cycles.filter_width=1.224
sc.view_settings.view_transform='AgX'
sc.view_settings.look='AgX - Medium High Contrast'
sc.view_settings.exposure=-.247
sc.world=bpy.data.worlds.new('Soft light')
sc.world.use_nodes=True
bg=sc.world.node_tree.nodes.get('Background')
bg.inputs[0].default_value=(.87,.918,1,1)
bg.inputs[1].default_value=.421

def collection(name):
    c=bpy.data.collections.new(name)
    sc.collection.children.link(c)
    return c
sculpt=collection('01   ·   Body')
portrait=collection('02   ·   Face')
coat=collection('03   ·   Groom')
set_c=collection('04   ·   Studio')
cameras=collection('05   ·   Portraits')

origin=Vector((.0119,-.2018,.196))
head=Euler((radians(-11.82),radians(3.26),radians(52.1)),'XYZ')
control=bpy.data.objects.new('Head  ·  pivot',None)
portrait.objects.link(control)
control.location=origin
control.rotation_euler=head
control.empty_display_size=.014
control.hide_render=True
control.hide_set(True)

def lin(color):
    s=np.maximum(.0001,color.astype('f')/255)
    rr=np.where(s<.04045,s/12.92,((s+.055)/1.055)**2.4)
    return np.c_[rr,np.ones(len(rr),'f')]

def material(name,kind):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    nt=m.node_tree
    nd=nt.nodes
    nodes=nd.get('Principled BSDF')
    nodes.location=(0,0)
    nd.get('Material Output').location=(395,20)
    tint=nd.new("ShaderNodeAttribute")
    tint.attribute_name='Pigment'
    tint.location=(-580,15)
    tint.label='Pigment'
    nt.links.new(tint.outputs['Color'],nodes.inputs['Base Color'])
    nodes.inputs['Roughness'].default_value=.785
    nodes.inputs['Specular IOR Level'].default_value=.089
    if kind in ("strand","vellus"):
        nd.remove(nodes)
        diffuse=nd.new('ShaderNodeBsdfDiffuse')
        diffuse.location=(-235,38)
        diffuse.inputs['Roughness'].default_value=.26
        glow=nd.new('ShaderNodeEmission')
        glow.location=(-230,-151)
        glow.inputs['Strength'].default_value=.102 if kind=='vellus' else .174
        growth=nd.new("ShaderNodeAttribute")
        growth.attribute_name='Growth'
        growth.location=(-587,276)
        nt.links.new(growth.outputs['Vector'],diffuse.inputs['Normal'])
        add=nd.new('ShaderNodeAddShader')
        add.location=(75,0)
        nt.links.new(tint.outputs['Color'],diffuse.inputs['Color'])
        nt.links.new(tint.outputs['Color'],glow.inputs['Color'])
        nt.links.new(diffuse.outputs[0],add.inputs[0])
        nt.links.new(glow.outputs[0],add.inputs[1])
        nt.links.new(add.outputs[0],nd.get('Material Output').inputs['Surface'])
    if kind=='eye':
        nodes.inputs['Roughness'].default_value=.097
        nodes.inputs['IOR'].default_value=1.38
        nodes.inputs['Specular IOR Level'].default_value=.13
        nodes.inputs['Coat Weight'].default_value=.024
        nodes.inputs['Coat Roughness'].default_value=.105
        nt.links.new(tint.outputs['Color'],nodes.inputs['Emission Color'])
        nodes.inputs['Emission Strength'].default_value=.058
    if kind in ['nose','pads','lid','lip','whisker']:
        nodes.inputs['Roughness'].default_value={'lip':.46,'lid':.34,'nose':.445,'whisker':.37,'pads':.565}[kind]
        nodes.inputs['Specular IOR Level'].default_value=.256
        if kind=='nose':
            noise=nd.new('ShaderNodeTexNoise')
            noise.location=(-591,-264)
            noise.inputs['Scale'].default_value=61
            noise.inputs['Detail'].default_value=2.4
            bump=nd.new('ShaderNodeBump')
            bump.location=(-268,-266)
            bump.inputs['Strength'].default_value=.234
            bump.inputs['Distance'].default_value=.00015
            nt.links.new(noise.outputs['Fac'],bump.inputs['Height'])
            nt.links.new(bump.outputs[0],nodes.inputs['Normal'])
    return m

mats={}
def get_mat(kind):
    tag='undercoat' if kind in ('head','ear','tail','body') else kind
    if tag not in mats:
        mats[tag]=material(tag.title(),tag)
    return mats[tag]

def set_colors(data,c):
    attr=data.attributes.new('Pigment', 'FLOAT_COLOR','POINT')
    attr.data.foreach_set('color',lin(c).ravel())
    if hasattr(data,'color_attributes'):
        try:
            data.color_attributes.active_color_index=0
        except Exception:
            pass

def add_part(path):
    d=np.load(path)
    name=path.stem[2:]
    kind=str(d['kind'])
    isface=bool(d['head'])
    verts=d['v']*.01
    f=d['f']
    me=bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set('co',verts.ravel())
    me.loops.add(f.size)
    me.polygons.add(len(f))
    me.loops.foreach_set('vertex_index',f.ravel())
    me.polygons.foreach_set('loop_start',np.arange(0,f.size,3,dtype='i'))
    me.polygons.foreach_set('use_smooth',np.ones(len(f),bool))
    me.update(calc_edges=True)
    set_colors(me,d['c'])
    ob=bpy.data.objects.new(name,me)
    (portrait if isface else sculpt).objects.link(ob)
    if isface: ob.parent=control
    me.materials.append(get_mat(kind))
    if not groom or 'h' not in d: return
    pts=d['h']
    hair=bpy.data.hair_curves.new('Fur · '+name)
    obj=bpy.data.objects.new('Fur · '+name,hair)
    coat.objects.link(obj)
    if isface: obj.parent=control
    hair.add_curves([pts.shape[1]]*len(pts))
    hair.attributes['position'].data.foreach_set('vector',(pts*.01).ravel())
    rad=hair.attributes.new('radius','FLOAT','POINT')
    rad.data.foreach_set('value',(d['r']*.01).ravel())
    set_colors(hair,d['k'].reshape(-1,3))
    growth=hair.attributes.new('Growth','FLOAT_VECTOR','POINT')
    norm=d['gn']
    if isface:
        norm=norm@np.asarray(head.to_matrix(),dtype='f').T
    growth.data.foreach_set('vector',np.repeat(norm,4,axis=0).ravel())
    hair.materials.append(get_mat('vellus' if isface else 'strand'))
    hair.update_tag()

for p in sorted(root.glob('*.npz')):
    add_part(p)
print('Cat ready',flush=True)

def place(ob,pos,at):
    ob.location=pos
    ob.rotation_euler=(Vector(at)-Vector(pos)).to_track_quat('-Z','Y').to_euler()

def softbox(name,position,power,width,height,temp,target=(0,-.053,.185)):
    light=bpy.data.lights.new(name,type='AREA')
    light.energy=power
    light.shape='RECTANGLE'
    light.size=width
    light.size_y=height
    light.color=temp
    ob=bpy.data.objects.new(name,light)
    set_c.objects.link(ob)
    place(ob,position,target)
    ob.hide_set(True)
    return ob
softbox('Key · silk',(-.382,-.696,.896),15.75,.329,.322,(1.,.952,.916))
softbox('Fill · window',(.798,-.301,.845),6.387,.284,.484,(.871,.939,1.))
softbox('Back · strip',(.08,.515,.806),18.641,.728,.361,(1.,.939,.867))
softbox('Catchlight',(.309,-.745,.572),1.419,.157,.043,(1.,1.,1.))
mesh=bpy.data.meshes.new('Seamless')
profile=[(1.375+.555*sin(i*math.pi/30),.555*(1-cos(i*math.pi/30))) for i in range(16)]
profile.append((1.93,4.))
ring=96
v=[(r*cos(i*math.tau/ring),r*sin(i*math.tau/ring),z) for r,z in profile for i in range(ring)]
faces=[tuple(range(ring))]
for j in range(len(profile)-1):
    for i in range(ring):
        k,l=j*ring+i,j*ring+(i+1)%ring
        faces.append((k,k+ring,l+ring,l))
mesh.from_pydata(v,[],faces)
mesh.polygons.foreach_set('use_smooth',np.ones(len(faces),bool))
floor=bpy.data.objects.new('Seamless',mesh)
set_c.objects.link(floor)
paper=bpy.data.materials.new('Oat · backdrop')
paper.use_nodes=True
bs=paper.node_tree.nodes.get('Principled BSDF')
bs.inputs['Base Color'].default_value=(.634,.615,.593,1)
bs.inputs['Emission Color'].default_value=(.761,.723,.679,1)
bs.inputs['Emission Strength'].default_value=.14
bs.inputs['Roughness'].default_value=.874
bs.inputs['Specular IOR Level'].default_value=.126
mesh.materials.append(paper)
floor.hide_set(True)

def camera(name,az,el,at,dist,width,aspect):
    cd=bpy.data.cameras.new(name)
    c=bpy.data.objects.new(name,cd)
    cameras.objects.link(c)
    cd.sensor_fit='HORIZONTAL'
    cd.lens=cd.sensor_width*dist/width
    cd.clip_start=.004
    cd.clip_end=200
    cd.display_size=.08
    cd.passepartout_alpha=1
    a,b=map(radians,[az,el])
    direction=Vector((sin(a)*cos(b),-cos(a)*cos(b),sin(b)))
    place(c,Vector(at)+dist*direction,at)
    c.hide_set(True)
    return c,aspect
def local(x,y,z):
    return origin+head.to_matrix()@Vector((x,y,z))
views={
    'full':camera('01   ·   Portrait',43,4.56,(.011,-.013,.15),1.18,.665,1.362),
    'side':camera('03   ·   Profile',104,2.6,(.013,-.022,.174),1.511,.697,1.612),
    'back':camera('04   ·   Coat',-136,49,(0,-.018,.134),1.177,.754,1.147),
    'top':camera('06   ·   Overhead',15,54,(.035,-.016,.128),1.19,.789,1.0),
    'front':camera('07   ·   Front',3,7,(.031,-.028,.145),1.142,.552,1.0)
}
def matched_view(name,angles,dist,px,py,w,h,lens):
    # Input camera orientation is in the head's coordinate system.
    capture=Euler(tuple(radians(a) for a in angles),'ZXY').to_matrix()
    axes=head.to_matrix()@capture.transposed()
    offset=-axes.col[1]
    obj,aspect=camera(name,0,0,origin,dist,w*dist/lens,w/h)
    obj.location=origin+offset*dist
    obj.rotation_euler=Matrix((axes.col[0],axes.col[2],offset)).transposed().to_euler()
    obj.data.shift_x=.5-px/w
    obj.data.shift_y=(py-h*.5)/w
    return obj,aspect
views['face']=matched_view('02   ·   Pidan',(1.074,1.929,13.002),8.15/13.3463,135.35,154.193,320,292,815)
views['near']=camera('05   ·   Pidan three quarters',88,14.6,local(0,-.031,.012),.678,.259,1.152)
if view!='skip' and 'fit' in view:
    views['fit']=matched_view('Check',(10.33,-.28,8.07),8.15/13.25,226.5,257.6,500,500,1579.45)
if 'compare' in view:
    views['compare']=matched_view('Compare',(-10.1,6.63,51.16),8.15/12.63,102.35,152.17,251,258,815)
if 'angle' in view:
    views['angle']=camera('Turn',14.5,6.4,local(0,-.021,.007),.676,.247,1.152)
if 'snout' in view:
    views['snout']=camera('Muzzle',33,14,local(0,-.071,-.033),.484,.077,1.67)
if 'detail' in view:
    views['detail']=camera('Lids',31,17,local(-.029,-.058,0),.484,.053,1.45)
close_lens=views['face'][0].data.dof
close_lens.use_dof=True
close_lens.focus_distance=.55
close_lens.aperture_fstop=11.7
close_lens.aperture_blades=9
near_lens=views['near'][0].data.dof
near_lens.use_dof=True
near_lens.focus_distance=.643
near_lens.aperture_fstop=10.5
near_lens.aperture_blades=9
def set_cam(tag):
    sc.camera,aspect=views[tag]
    sc.render.resolution_x=size
    sc.render.resolution_y=round(size/aspect)

def setup_view():
    for screen in bpy.data.screens:
        for ar in screen.areas:
            if ar.type=='VIEW_3D':
                space=ar.spaces.active
                space.overlay.show_overlays=False
                space.clip_start=.0007
                space.clip_end=55
                space.shading.type='SOLID'
                space.shading.color_type='VERTEX'
                space.shading.light='STUDIO'
                space.shading.show_cavity=True
                space.shading.cavity_type='WORLD'
                region=space.region_3d
                region.view_rotation=views['face'][0].rotation_euler.to_quaternion()
                region.view_distance=.329
                region.view_location=local(0,-.03,.011)
                region.view_perspective='PERSP'
                space.lens=53
if 'save' in args:
    set_cam('full')
    sc.cycles.samples=64
    sc.cycles.adaptive_min_samples=8
    sc.render.resolution_x=2208
    sc.render.resolution_y=1621
    sc.render.filepath='//Portrait.png'
    setup_view()
    bpy.context.preferences.filepaths.save_version=0
    runtime_device=sc.cycles.device
    sc.cycles.device='CPU'
    bpy.ops.wm.save_as_mainfile(filepath=str(output/'Cat.blend'),compress=True)
    sc.cycles.samples=samples
    sc.cycles.device=runtime_device
if view!='skip':
    for tag in view.split(','):
        set_cam(tag)
        if 'deliver' in args and tag=='face':
            sc.render.resolution_x=1620
            sc.render.resolution_y=1480
        target=output/{'full':'Portrait','face':'Face','side':'Profile','near':'ThreeQuarter'}[tag] if 'deliver' in args else root/tag
        sc.render.filepath=str(target)+'.png'
        bpy.ops.render.render(write_still=True)
