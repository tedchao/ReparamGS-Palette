#!/usr/bin/env python3

import numpy as np
from scipy.spatial import ConvexHull, Delaunay
from scipy.sparse import coo_matrix
from scipy.optimize import nnls
from simplify_convexhull import *
from PIL import Image
import cv2

import pyximport
pyximport.install(reload_support=True)
from GteDistPointTriangle import *

def RGB_to_RGBXY( img ):
    '''
    Given: np array of images (shape: width, hegith, 3)
    
    Return: An image with RGBXY. (shape: width x hegith, 5)
    '''
    width, height = img.shape[0], img.shape[1]
    img_rgbxy = np.zeros( ( width, height, 5 ) )
    
    for i in range( width ):
        for j in range( height ):
            img_rgbxy[i, j, :3] = img[i, j]
            img_rgbxy[i, j, 3:5] = (1/max(width, height)) * np.array( [i, j] )
    img_rgbxy = img_rgbxy.reshape( ( -1, 5 ) )
    return img_rgbxy

def ab_to_abxy( img ):
    ### Given: img as np array
    ### Return: augmented array for abxy (ab means 'ab' from 'lab' space)
    width, height = img.shape[0], img.shape[1]
    img_abxy = np.zeros( ( width, height, 4 ) )
    img_abxy[:, :, :2] = img[:, :, 1:]
    img_abxy[:, :, 2] = ( 1 / max( width, height ) ) * np.arange( width )[:, np.newaxis]
    img_abxy[:, :, 3] = ( 1 / max( width, height ) ) * np.arange( height )
    return img_abxy
    
def project_onto_rgb_hull( RGB_palette, data ):
    ### Given: RGB simplified convex hull, all data
    ### Return: all projected data onto RGB hull if they are outside the hull
    print( 'Project pixels outside onto RGB hull.' )
    hull = ConvexHull( RGB_palette ) 
    tri = Delaunay( RGB_palette )
    simplices = tri.find_simplex( data, tol=1e-6 )
    
    for i in range( data.shape[0] ):
        if simplices[i] < 0:
            #print(data[i])
            dist_list=[]
            for j in range( hull.simplices.shape[0] ):
                result = DCPPointTriangle( data[i], hull.points[hull.simplices[j]] )
                dist_list.append( result )
            #print('not sort: ', dist_list)
            sort_dist = sorted( dist_list, key=lambda d: d['distance'] )
            #print('sorted: ', sort_dist)
            data[i] = sort_dist[0]['closest']
            #print(data[i])
            #print('--------------')
    print( 'Done projection.' )
    return data

def RGBXY_weights( RGB_palette, RGBXY_data ):
    RGBXY_hull_vertices = RGBXY_data[ ConvexHull( RGBXY_data ).vertices ]
    W_RGBXY = Delaunay_coordinates( RGBXY_hull_vertices, RGBXY_data )
    # Optional: Project outside RGBXY_hull_vertices[:,:3] onto RGB_palette convex hull.
    W_RGB = Star_coordinates( RGB_palette, RGBXY_hull_vertices[:,:3] )
    return W_RGBXY.dot( W_RGB )

def Star_coordinates( vertices, data, space='RGB' ):
    ## Find the star vertex
    star = np.argmin( np.linalg.norm( vertices, axis=1 ) ) 
    ## Make a mesh for the palette 
    hull = ConvexHull( vertices ) 
    ## Star tessellate the faces of the convex hull 
    simplices = [ [star] + list(face) for face in hull.simplices if star not in face ] 
    barycoords = -1*np.ones( ( data.shape[0], len(vertices) ) ) 
    if space == 'AB':
        data = project_onto_ab_hull( vertices, data )
    else:
        data = project_onto_rgb_hull( vertices, data )
    ## Barycentric coordinates for the data in each simplex 
    for s in simplices: 
        s0 = vertices[s[:1]]
        # if ill-conditioned, then solve it in LS
        if np.isinf( np.linalg.cond( (vertices[s[1:]]-s0).T ) ):
            b = np.linalg.lstsq( (vertices[s[1:]]-s0).T, (data-s0).T, rcond=None )[0].T
            '''
            rhs_size = ((data-s0).T).shape[1]
            b = np.zeros( ( rhs_size, 3 ) )
            for i in range( rhs_size ):
                b[i, :] = nnls( (vertices[s[1:]]-s0).T, (data-s0).T[:,i] )[0]
            '''
        else:
            b = np.linalg.solve( (vertices[s[1:]]-s0).T, (data-s0).T ).T 
        b = np.append( 1-b.sum(axis=1)[:,None], b, axis=1 ) 
        ## Update barycoords whenever data is inside the current simplex (with threshold). 
        mask = (b>=-1e-8).all(axis=1) 
        barycoords[mask] = 0. 
        barycoords[np.ix_(mask,s)] = b[mask] 
    return barycoords 
 
def Delaunay_coordinates( vertices, data, space = 'RGB' ): # Adapted from Gareth Rees 
    if space == 'AB':
        data = project_onto_ab_hull( vertices, data )
    else:
        data = project_onto_rgb_hull( vertices, data )
    # Compute Delaunay tessellation. 
    tri = Delaunay( vertices ) 
    # Find the tetrahedron containing each target (or -1 if not found). 
    simplices = tri.find_simplex(data, tol=1e-6) 
    assert (simplices != -1).all() # data contains outside vertices. 
    # Affine transformation for simplex containing each datum. 
    X = tri.transform[simplices, :data.shape[1]] 
    # Offset of each datum from the origin of its simplex. 
    Y = data - tri.transform[simplices, data.shape[1]] 
    # Compute the barycentric coordinates of each datum in its simplex. 
    b = np.einsum( '...jk,...k->...j', X, Y ) 
    barycoords = np.c_[b,1-b.sum(axis=1)] 
    # Return the weights as a sparse matrix. 
    rows = np.repeat(np.arange(len(data)).reshape((-1,1)), len(tri.simplices[0]), 1).ravel() 
    cols = tri.simplices[simplices].ravel() 
    vals = barycoords.ravel() 
    return coo_matrix( (vals,(rows,cols)), shape=(len(data),len(vertices)) ).tocsr()
    