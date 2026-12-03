"""Locate unoccluded tool rings by matching paired RGB edges near a pose prior."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

ANGLES = np.linspace(0, 2 * np.pi, 64, endpoint=False)
CIRCLE = np.column_stack((np.cos(ANGLES), np.sin(ANGLES))).astype('float32')
FACTORS = np.arange(.82, 1.52, .026, dtype='float32')
PAIR_I, PAIR_O = np.array([(i, j) for i, r in enumerate(FACTORS) for j, s in enumerate(FACTORS)
                          if .87 <= r <= 1.10 and 1.13 <= s / r <= 1.43]).T


@dataclass
class Ring:
    center: np.ndarray
    radius: np.ndarray
    outer: np.ndarray
    inner: np.ndarray
    score: float
    rgb_evidence: float
    coverage: float
    origin: str


def ellipse(points):
    if len(points) < 12:
        return None
    try:
        center, diameters, angle = cv2.fitEllipseAMS(np.asarray(points, 'float32'))
    except cv2.error:
        return None
    xy = np.asarray(center)
    diameters = np.asarray(diameters)
    if min(diameters) <= 0 or not np.isfinite([*xy, *diameters, angle]).all():
        return None
    t = np.radians(angle)
    rotate = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    return xy, diameters / 2, rotate


def fit_proximity(proposal, projected):
    center, radius, _ = proposal
    distance = np.linalg.norm(projected[:, :2]-center, axis=1)
    ratio = max(radius) / projected[:, 2]
    possible = (ratio >= .62) & (ratio <= 1.42)
    return min(np.min(distance[possible] / (22 + .90 * projected[possible, 2]), initial=np.inf), 4.)


def candidates(roi, previous, projected):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    channels = [cv2.GaussianBlur(gray, (5,5), 0)]
    # Chromatic contrast recovers the reflective wire over skin or the pink pad.
    for plane in (lab[:,:,1],lab[:,:,2]):
        channels.append(cv2.GaussianBlur(plane,(5,5),0))
    edges = [cv2.Canny(channels[0], a,b,L2gradient=True) for a,b in ((14,36),(29,67),(42,105))]
    chroma = cv2.bitwise_or(cv2.Canny(channels[1],11,26,L2gradient=True),cv2.Canny(channels[2],11,26,L2gradient=True))
    combined = cv2.bitwise_or(edges[0], chroma)
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    edges.extend((combined, closed))
    adaptive = cv2.createCLAHE(1.8, (5, 5)).apply(channels[0])
    adaptive_edges = cv2.Canny(adaptive, 20, 55, L2gradient=True)
    edges.extend((adaptive_edges, cv2.morphologyEx(adaptive_edges, cv2.MORPH_CLOSE, np.ones((4, 4), np.uint8))))
    min_size=max(4., np.median(projected[:,2])*.14)
    max_size=np.max(projected[:,2])*1.55
    max_dim=np.array(gray.shape[::-1])
    unique = set()
    sources = [(edge, 'RGB') for edge in edges] + [(previous.astype(np.uint8), 'SAM')]
    for channel, origin in sources:
        contours=cv2.findContours(channel,cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
        for contour in contours:
            if not 28 <= len(contour) <= 1600:
                continue
            b=cv2.boundingRect(contour)
            if max(b[2:]) < max(16., 1.05 * np.min(projected[:,2])):
                continue
            shape=ellipse(contour)
            if shape is None:
                continue
            center,radius,rotation=shape
            if min(radius) < min_size or max(radius) > max_size or max(radius)/min(radius) > 4.4:
                continue
            if np.any(center<10) or np.any(center>max_dim-11):
                continue
            residual=np.linalg.norm(((contour.reshape(-1,2)-center) @ rotation.T)/radius,axis=1)-1.
            if np.quantile(np.abs(residual),.8)>.18:
                continue
            for factor in (1., .81 if origin == 'RGB' else .82):
                proposal=(center, radius*factor, rotation)
                distance=fit_proximity(proposal,projected)
                if distance>1.10:
                    continue
                identify=tuple(np.rint(np.r_[center/3.,radius*factor/3.,rotation[0]/.18]).astype(int))
                if identify in unique:
                    continue
                unique.add(identify)
                yield proposal,distance,origin


def derivatives(image):
    yuv=cv2.cvtColor(image,cv2.COLOR_BGR2LAB).astype('float32')
    plane = cv2.GaussianBlur(yuv, (5,5), 1.10)
    gx=cv2.Sobel(plane,-1,1,0,ksize=3,scale=.125)
    gy=cv2.Sobel(plane,-1,0,1,ksize=3,scale=.125)
    return gx,gy


def polar_samples(shape, gx, gy):
    center, radius, rotation = shape
    loop = (CIRCLE * radius) @ rotation
    normal = (CIRCLE / radius) @ rotation
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    coords=(center+FACTORS[:,None,None]*loop).astype('float32')
    mx,my=np.ascontiguousarray(coords[:,:,0]),np.ascontiguousarray(coords[:,:,1])
    gradient=cv2.remap(gx,mx,my,cv2.INTER_LINEAR)*normal[None,:,0,None]
    gradient+=cv2.remap(gy,mx,my,cv2.INTER_LINEAR)*normal[None,:,1,None]
    gradient*=np.array([1.,1.6,1.35])
    strength=np.linalg.norm(gradient,axis=2)
    return loop,gradient,strength


def evaluate(shape, distance, origin, gradients, hand):
    center, radius, _ = shape
    loop, gradient, strength = polar_samples(shape, *gradients)
    # Gradients from the two edges of the metal often have opposite polarity.
    # Check both so dark ring interiors and printed background edges do not win.
    bound=np.minimum(strength[PAIR_I],strength[PAIR_O])
    opposition=np.sum(gradient[PAIR_I]*gradient[PAIR_O],axis=-1)<0
    score_ang=np.minimum(bound/6.,1.) * np.where(opposition,1.,.70)
    score=score_ang.mean(axis=1)
    midpoint=(FACTORS[PAIR_I]+FACTORS[PAIR_O])*.5
    score-=.055 * np.abs(midpoint - 1.12)
    best=int(np.argmax(score))
    inside,outside=FACTORS[PAIR_I[best]],FACTORS[PAIR_O[best]]
    if score[best]<.36:
        return None
    angular=np.arange(len(CIRCLE))
    # Follow the same annulus through modest deviations from a perfect ellipse.
    weights=np.abs(FACTORS[PAIR_I]-inside)[:,None]+np.abs(FACTORS[PAIR_O]-outside)[:,None]
    options=(np.abs(FACTORS[PAIR_I]-inside)<.10)&(np.abs(FACTORS[PAIR_O]-outside)<.12)
    local=np.flatnonzero(options)
    selected=local[np.argmax(score_ang[local] - 1.30*weights[local],axis=0)]
    coverage=float((bound[selected,angular]>2.65).mean())
    degree=np.minimum(bound[selected,angular]/6.,1.)*np.where(opposition[selected,angular],1.,.70)
    octants=degree.reshape(8,-1).mean(axis=1)
    if coverage<.66 or min(octants)<.135 or (octants<.36).sum()>2:
        return None
    rin=gaussian_filter1d(FACTORS[PAIR_I[selected]],1.3,mode='wrap')
    rout=gaussian_filter1d(FACTORS[PAIR_O[selected]],1.3,mode='wrap')
    rim_mid=np.rint(center+loop*((rin+rout)/2)[:,None]).astype(int)
    if ((rim_mid<0).any() or (rim_mid>=np.array(hand.shape[::-1])).any()):
        return None
    occlusion=hand[rim_mid[:,1],rim_mid[:,0]].mean()
    if occlusion>.38:
        return None
    quality=float(score[best]*.52 + degree.mean()*.32 + .16*coverage)
    rank = float(quality - .105 * distance - .18 * occlusion)
    return Ring(center, radius, center + loop * rout[:, None], center + loop * rin[:, None], rank, quality,
                coverage, origin)


def rings(image, previous, hand, projected, threshold=.38):
    if len(projected)==0:
        return []
    gradients=derivatives(image)
    scored=[]
    for shape, distance, origin in candidates(image, previous, projected):
        match = evaluate(shape, distance, origin, gradients, hand)
        if match is not None and match.score>=threshold:
            scored.append(match)
    selected=[]
    for proposal in sorted(scored,key=lambda c:c.score,reverse=True):
        if any(np.linalg.norm(curr.center-proposal.center) < (.62*(max(proposal.radius)+max(curr.radius)))
               for curr in selected):
            continue
        selected.append(proposal)
        if len(selected)==2:
            break
    return selected


MIN_SINGLE = .64
MIN_SUPPORTED = .51


def corroborate(proposals, cameras):
    """Keep strong rings and corroborate borderline detections in time or across views."""
    neighbors = {}
    by_frame = {}
    for name, track in proposals.items():
        camera=cameras[name]
        for frame, detections in track.items():
            for i, detection in enumerate(detections):
                center=np.asarray(detection['center'])
                size=np.ptp(np.asarray(detection['outer']),axis=0)
                item=(name,frame,i)
                ray=camera.normalize(center)
                neighbors[item]=(center,size,detection['score'])
                by_frame.setdefault(frame,[]).append((item, ray))

    cross_views = set()
    for instances in by_frame.values():
        for (one, ray1), (two, ray2) in combinations(instances, 2):
            if one[0]==two[0]:
                continue
            a, b = (cameras[key[0]] for key in (one, two))
            xyz = cv2.triangulatePoints(a.T_cam_board[:3], b.T_cam_board[:3],
                                        ray1[:, None], ray2[:, None]).ravel()
            if abs(xyz[-1]) < 1e-9:
                continue
            point=xyz[:3]/xyz[-1]
            depths=[camera.to_camera(point)[2] for camera in (a,b)]
            if not all(d>.10 for d in depths):
                continue
            errors = [np.linalg.norm(camera.project(point) - neighbors[key][0]) / camera.focal
                      for camera, key in ((a, one), (b, two))]
            if -.045 <= point[2] <= .38 and max(errors) <= .0055:
                cross_views.update((one, two))

    result={camera:{} for camera in proposals}
    for item,(origin,size,score) in neighbors.items():
        name,frame,i=item
        n=int(frame)
        count=0
        for gap in (-6,-4,-2,-1,1,2,4,6):
            other=f'{n+gap:04d}'
            distance = min(22, abs(gap)*5) + .28*max(size)
            for j, proposal in enumerate(proposals[name].get(other, [])):
                center,r,_=neighbors[name,other,j]
                sr=max(r)/max(size)
                if proposal['score'] >= MIN_SUPPORTED and np.linalg.norm(center-origin) <= distance and .65<sr<1.54:
                    count+=1
                    break
        cross=item in cross_views
        if score>=MIN_SINGLE or (score>=MIN_SUPPORTED and (cross or count>=2)):
            tagged={**proposals[name][frame][i], 'temporal_support':count, 'multi_view_support':cross,
                    'outer_margin_px':1.5,'hole_margin_px':2.5}
            result[name].setdefault(frame,[]).append(tagged)
    return result


def polygon_pair(outer, inner, origin, shape, scale):
    outputs=[]
    for vertices in (outer, inner):
        mask=np.zeros(shape,dtype=np.uint8)
        cv2.fillPoly(mask,[np.rint((np.asarray(vertices)-origin)*scale).astype(np.int32)],1)
        outputs.append(mask.astype(bool))
    return outputs


def merge(prior, proposals, origin, scale):
    out = prior.copy()
    for ring in proposals:
        annulus, hole = polygon_pair(ring['outer'], ring['inner'], origin, out.shape, scale)
        for func, bits, margin in ((cv2.dilate, annulus, ring['outer_margin_px']),
                                   (cv2.erode, hole, ring['hole_margin_px'])):
            radius=round(margin * float(np.mean(scale)))
            if radius:
                shape=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
                bits[:] = func(bits.astype(np.uint8), shape).astype(bool)
        out |= annulus
        out &= ~hole
    return out

