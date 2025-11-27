import os

import jax.numpy as jnp
import jax
import numpy as np

def saveNormal(normal,light,filepath):
    # save Normal to file <mal,light>
    Info=jnp.concatenate([normal,light],axis=-1)
    jnp.save(filepath,Info)

def saveNormal3D(pts,normal,light,filepath):
    # save Normal to file <mal,light>
    Info=jnp.concatenate([pts,normal,light],axis=-1)
    jnp.save(filepath,Info)

def getNearestNormal(normals,normal):
    # normal=normal[...,None,:]
    normal = normal[..., None, :]
    normals = normals[None, None, ...]
    score=(1.0 - jnp.sum(normals * normal, axis=-1))
    # id=jnp.argmin(score, axis=-1)
    sort=jnp.argsort(score, axis=-1)
    id=sort[...,:10]

    return id


def getLight(normal,filepath):
    # find Normal
    normal_light = jnp.load(filepath)  # n_images, 3, 5
    light = normal_light[...,-1]
    normals =normal_light[...,:-1]
    id=getNearestNormal(normals,normal)

    light_near = light[id]
    light_near = (1 / 200. * light_near).sum(axis=-1)

    # weighttest = jnp.arange(200, 0, -1)
    # light_near = (weighttest* light_near).sum(axis=-1)/weighttest.sum()




    return light_near



def getNearestNormal3D(pts,pt,normals,normal):
    # normal=normal[...,None,:]
    normal = normal[..., None, :].astype(jnp.float16)
    normals = normals[None, None, ...]
    distance= jnp.sqrt(jnp.sum((pts[None,...]-pt[...,None,:].astype(jnp.float16))**2,axis=-1))


    distance_score = jnp.tanh(distance)*50
    distance_score = jnp.where(distance >10, jnp.ones_like(distance) * 100, distance_score)

    
    normal_sore=(1.0 - jnp.sum(normals * normal, axis=-1))
    
    normal_sore=jnp.where(normal_sore>1,jnp.ones_like(normal_sore)*100,normal_sore)

    score =jnp.exp(distance_score)*jnp.exp(normal_sore)

    idlist=[]
    # id = jnp.argmin(score,axis=-1)
    id = jnp.argsort(score, axis=-1)[...,:10]
    return id

def getLight3D(pt,normal,normal_light):
    # find Normal
    # normal_light = jnp.load(filepath)  # n_images, 3, 5
    light = normal_light[...,-1]
    normals = normal_light[...,3:-1]
    pts = normal_light[...,:3]
    id = getNearestNormal3D(pts,pt,normals,normal)

    light_near = light[id]
    light_near = (1 /10. * light_near).sum(axis=-1)

   



    return light_near

