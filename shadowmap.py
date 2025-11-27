import os

import cv2

import numpy as np
import jax.numpy as jnp

from internal import utils, ref_utils


def getshadowmapHDR(filepath,hdr_name,id):
    file=f"distance_percentile_95_{id}.tiff"
    if os.path.exists(os.path.join(filepath,hdr_name,file)):
        image = utils.load_img(os.path.join(filepath,hdr_name,file))
    else:
        return None

    image =jnp.array(image)
    return image


def getshadowmap(FILEPATH,id):

    zpad = 3
    idx_to_str = lambda idx: str(idx).zfill(zpad)
    id = idx_to_str(id)
    file=f"distance_percentile_95_{id}.tiff"
    image = utils.load_img(
        os.path.join(FILEPATH, file))
    image =jnp.array(image)

    return image

def getLightViewdepth(lightInfo,pts,shadowMap):
    # get the max weights points?
    # get the depth map? get shadow


    # get lightView camera pose
    cam2worlds=lightInfo['camtoworlds']
    R=cam2worlds[:,:-1]
    T = cam2worlds[:,-1]
    K=lightInfo['K']
    H=lightInfo['H']
    W=lightInfo['W']
    focal=lightInfo['focal']*0.001


    cameraViewPts=jnp.matmul(jnp.linalg.inv(R), (pts[..., None]-T[..., None]))
    cameraViewPts=jnp.matmul(jnp.array([[1,0,0],[0,-1,0],[0,0,-1]]), cameraViewPts)
    # directions1=jnp.matmul(R.transpose(), (directions[..., None]-T[..., None]))
    # jax.debug.print("directions{}",directions1.squeeze(-1))

    imagePts=jnp.matmul(K,cameraViewPts).squeeze(-1)
    eps=jnp.finfo(jnp.float32).eps
    w=imagePts[...,-1]
    w=jnp.where(w==0,eps,w)
    imagePts=imagePts/w[...,None]
    imagePts=imagePts[...,:-1]

    # clamp W,H
    imageU_clip=jnp.clip(imagePts[...,0],0,W-1)
    imageV_clip = jnp.clip(imagePts[..., 1],0,H-1)


    imagePts_clip =jnp.concatenate([imageV_clip[...,None],imageU_clip[...,None]],axis=-1).astype(jnp.int32)

    depth=shadowMap.at[imagePts_clip[...,0], imagePts_clip[...,1]].get()

    setoutliners=True
    if setoutliners is True:
        depthnew=jnp.where(imagePts[...,0]<0,jnp.broadcast_to(100,depth.shape),depth)
        depthnew = jnp.where(imagePts[..., 0] >=W, jnp.broadcast_to(100, depth.shape), depthnew)
        depthnew = jnp.where(imagePts[..., 1] <0, jnp.broadcast_to(100, depth.shape), depthnew)
        depthnew = jnp.where(imagePts[..., 1] >=H, jnp.broadcast_to(100, depth.shape), depthnew)
        depth=depthnew
   
    # OpenGL coordinate system.
    depth1 = cameraViewPts[..., -1, -1]

    return depth,depth1

def getVisibility(lightInfo,pts,tdist,shadowmap):
    depth,depth1=getLightViewdepth(lightInfo, pts, shadowmap)


    #TODO:z-buffer or t-buffer
    visibility=jnp.where(depth1<=depth+0.05, jnp.broadcast_to(1,tdist.shape),jnp.broadcast_to(0,tdist.shape))

    return visibility


def getLightViewPts(depth_median,viewInfo,lightInfo):
    view_cam2worlds = viewInfo['camtoworlds']
    view_R = view_cam2worlds[:3, :-1]
    view_T = view_cam2worlds[:3, -1]
    view_pixtocams = viewInfo['pixtocams']
    view_H = viewInfo['H']
    view_W = viewInfo['W']
    # focal = viewInfo['focal'] * 0.001
    i, j = np.meshgrid(np.arange(view_W, dtype=np.float32), np.arange(view_H, dtype=np.float32), indexing='xy')
    viewpts = np.stack([i, j, np.ones_like(i)], -1)

    cameraViewpts = np.matmul(view_pixtocams, viewpts[..., None])
    cameraViewpts = jnp.matmul(jnp.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]), cameraViewpts)
    cameraViewpts = cameraViewpts / cameraViewpts[..., -1, :][..., None] * (-1*depth_median[..., None, None])
    worldpts = np.matmul(view_R, cameraViewpts) + view_T[..., None]

    # wordview->lightview
    cam2worlds = lightInfo['camtoworlds']
    R = cam2worlds[:3, :-1]
    T = cam2worlds[:3, -1]
    lightViewPts = jnp.matmul(np.linalg.inv(R), (worldpts - T[..., None]))
    # lightViewPts = jnp.matmul(jnp.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]), lightViewPts)


    return lightViewPts

def addShadowVSM(depth_median,shadowmap,shadowmap2,viewInfo,lightInfo):
   


    lightViewPts=getLightViewPts(depth_median,viewInfo,lightInfo)
    lightViewdepths = -1*lightViewPts[..., -1, -1]


    K = lightInfo['K']
    H = lightInfo['H']
    W = lightInfo['W']
    lightViewPts=jnp.matmul(jnp.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]), lightViewPts)
    imagePts = jnp.matmul(K, lightViewPts).squeeze(-1)
    eps = jnp.finfo(jnp.float32).eps
    w = imagePts[..., -1]
    w = jnp.where(w == 0, eps, w)
    imagePts = imagePts / w[..., None]
    # jax.debug.print("p{}", imagePts)
    imagePts = imagePts[..., :-1]
    imagePts = imagePts.astype(np.int32)

    # clamp W,H
    imageU_clip = jnp.clip(imagePts[..., 0], 0, W-1)
    imageV_clip = jnp.clip(imagePts[..., 1], 0, H-1)


    imagePts_clip = jnp.concatenate([imageV_clip[..., None], imageU_clip[..., None]], axis=-1).astype(jnp.int32)
    # TODO:the pts out of bound?how to get visibility?

    shadowmap = np.asarray(shadowmap)
    shadowmap2 = np.asarray(shadowmap2)
    shadowfilter = cv2.boxFilter(shadowmap, -1, (8, 8), normalize=1)
    shadowfilter2 = cv2.boxFilter(shadowmap2, -1, (8, 8), normalize=1)
    depth = shadowfilter[imagePts_clip[..., 0], imagePts_clip[..., 1]]
    depth2 = shadowfilter2[imagePts_clip[..., 0], imagePts_clip[..., 1]]

    setoutliners = True
    if setoutliners is True:
        depthnew = jnp.where(imagePts[..., 0] < 0, jnp.broadcast_to(100, depth.shape), depth)
        depthnew = jnp.where(imagePts[..., 0] >= W, jnp.broadcast_to(100, depth.shape), depthnew)
        depthnew = jnp.where(imagePts[..., 1] < 0, jnp.broadcast_to(100, depth.shape), depthnew)
        depthnew = jnp.where(imagePts[..., 1] >= H, jnp.broadcast_to(100, depth.shape), depthnew)

        depthnew2 = jnp.where(imagePts[..., 0] < 0, jnp.broadcast_to(10000, depth.shape), depth2)
        depthnew2 = jnp.where(imagePts[..., 0] >= W, jnp.broadcast_to(10000, depth.shape), depthnew2)
        depthnew2 = jnp.where(imagePts[..., 1] < 0, jnp.broadcast_to(10000, depth.shape), depthnew2)
        depthnew2 = jnp.where(imagePts[..., 1] >= H, jnp.broadcast_to(10000, depth.shape), depthnew2)
        depth = depthnew
        depth2 = depthnew2



    theta=depth2-depth*depth
    probility=(theta+np.finfo(np.float32).eps)/(theta+(lightViewdepths-depth)**2+np.finfo(np.float32).eps)



    visibility = jnp.where(lightViewdepths <depth+0.03, jnp.broadcast_to(1, shadowmap.shape), probility)

    return visibility
def addShadowVSM(depth_median,shadowmap,shadowmap2,viewInfo,lightInfo):
    lightViewPts=getLightViewPts(depth_median,viewInfo,lightInfo)
    lightViewdepths = -1*lightViewPts[..., -1, -1]
    K = lightInfo['K']
    H = lightInfo['H']
    W = lightInfo['W']
    lightViewPts=jnp.matmul(jnp.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]), lightViewPts)
    imagePts = jnp.matmul(K, lightViewPts).squeeze(-1)
    eps = jnp.finfo(jnp.float32).eps
    w = imagePts[..., -1]
    w = jnp.where(w == 0, eps, w)
    imagePts = imagePts / w[..., None]
    imagePts = imagePts[..., :-1]
    imagePts = imagePts.astype(np.int32)

    # clamp W,H
    imageU_clip = jnp.clip(imagePts[..., 0], 0, W-1)
    imageV_clip = jnp.clip(imagePts[..., 1], 0, H-1)
    imagePts_clip = jnp.concatenate([imageV_clip[..., None], imageU_clip[..., None]], axis=-1).astype(jnp.int32)

    shadowmap = np.asarray(shadowmap)
    shadowmap2 = np.asarray(shadowmap2)
    shadowfilter = cv2.boxFilter(shadowmap, -1, (3, 3), normalize=1)
    shadowfilter2 = cv2.boxFilter(shadowmap2, -1, (3, 3), normalize=1)

    depth = shadowfilter[imagePts_clip[..., 0], imagePts_clip[..., 1]]
    depth2 = shadowfilter2[imagePts_clip[..., 0], imagePts_clip[..., 1]]

    setoutliners = True
    if setoutliners is True:
        depthnew = jnp.where(imagePts[..., 0] < 0, jnp.broadcast_to(100, depth.shape), depth)
        depthnew = jnp.where(imagePts[..., 0] >= W, jnp.broadcast_to(100, depth.shape), depthnew)
        depthnew = jnp.where(imagePts[..., 1] < 0, jnp.broadcast_to(100, depth.shape), depthnew)
        depthnew = jnp.where(imagePts[..., 1] >= H, jnp.broadcast_to(100, depth.shape), depthnew)

        depthnew2 = jnp.where(imagePts[..., 0] < 0, jnp.broadcast_to(10000, depth.shape), depth2)
        depthnew2 = jnp.where(imagePts[..., 0] >= W, jnp.broadcast_to(10000, depth.shape), depthnew2)
        depthnew2 = jnp.where(imagePts[..., 1] < 0, jnp.broadcast_to(10000, depth.shape), depthnew2)
        depthnew2 = jnp.where(imagePts[..., 1] >= H, jnp.broadcast_to(10000, depth.shape), depthnew2)
        depth = depthnew
        depth2 = depthnew2



    theta=depth2-depth*depth
    probility=(theta+np.finfo(np.float32).eps)/(theta+(lightViewdepths-depth)**2+np.finfo(np.float32).eps)



    visibility = jnp.where(lightViewdepths <depth+0.01, jnp.broadcast_to(1, shadowmap.shape), probility)
    return visibility
def getdistanceShadingWeights(depth_median,viewInfo,lightInfo):




    lightViewPts = getLightViewPts(depth_median,viewInfo, lightInfo)
    lightViewdepths = -1*lightViewPts[..., -1, -1]
    # lightViewdepths = jnp.where(lightViewdepths< 0, jnp.broadcast_to(1e6, lightViewdepths.shape), lightViewdepths)
    lightViewdepths=np.abs(lightViewdepths)
    weights=1./((lightViewdepths*lightViewdepths)+lightViewdepths+1)

    return weights,lightViewPts

def mergeShading(normal,lightInfo,save_fn,path_fn,idx_str,distanceShadingWeights=False,depth_median=None,viewInfo=None,k=0.02):
    #normal->lightview
    cam2worlds = lightInfo['camtoworlds']
    R = cam2worlds[:3, :-1]
    T = cam2worlds[:3, -1]

    normal=ref_utils.l2_normalize(normal)



  


    parellelLight=False
    if parellelLight:
        lightdirection = jnp.matmul(R, np.array([[0], [0], [1]]))
        lightdirection = ref_utils.l2_normalize_axis2(lightdirection)

        lightmap = np.broadcast_to(lightdirection[..., 0], normal.shape)

    else:
        lightViewPts = getLightViewPts(depth_median, viewInfo, lightInfo)
        lightdirection = -lightViewPts
        lightdirection = jnp.matmul(R, lightdirection)
        lightdirection = ref_utils.l2_normalize_axis2(lightdirection)
        lightmap = lightdirection[..., 0]

    shading = np.sum(lightdirection * normal[..., None], axis=-2)
    shading = np.clip(shading,0,1)

    if distanceShadingWeights:
        if viewInfo is None or depth_median is None:
            raise ValueError("viewInfo and depth_median can't be None.")
        weights,lightViewPts=getdistanceShadingWeights(depth_median,viewInfo,lightInfo)


        lightBoundary = False
        if lightBoundary:
            K = lightInfo['K']
            H = lightInfo['H']
            W = lightInfo['W']
            imagePts = jnp.matmul(K, lightViewPts).squeeze(-1)
            eps = jnp.finfo(jnp.float32).eps
            w = imagePts[..., -1]
            w = jnp.where(w == 0, eps, w)
            imagePts = imagePts / w[..., None]
            imagePts = imagePts[..., :-1]

            U=np.abs(imagePts[...,0]-W/2)
            V=np.abs(imagePts[...,1]-H/2)
            distance=np.sqrt(U*U+V*V)/100+0.2
            bdWeights=weights/distance
            weights=bdWeights*1.3

        distanceBoundary = True
        if distanceBoundary:
            lightViewPts=lightViewPts[...,0]
            distance=np.sqrt(lightViewPts[...,0]*lightViewPts[...,0]+lightViewPts[...,1]*lightViewPts[...,1]+lightViewPts[...,2]*lightViewPts[...,2])

            weights = 1. / (k * (distance * distance))

        shading = weights[..., None] * shading
   

    return shading





