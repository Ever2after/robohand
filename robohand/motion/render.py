"""CPU mesh projection for RGB overlays and depth residual measurements."""
import cv2
import numpy as np


def rasterize(camera, vertices, faces, colors=None):
    """Perspective-correct axial depth, with a z buffer and no graphics context."""
    height, width = camera.intrinsics['height'], camera.intrinsics['width']
    uv, z = camera.project(vertices)
    depth = np.full((height, width), np.inf, np.float32)
    image = np.zeros((height, width, 3), np.uint8)
    colors = np.full((len(vertices), 3), [100, 220, 190], np.uint8) if colors is None else colors
    for face in faces:
        if np.any(z[face] <= .005):
            continue
        triangle = uv[face]
        low = np.maximum(np.floor(triangle.min(axis=0)).astype(int), [0, 0])
        high = np.minimum(np.ceil(triangle.max(axis=0)).astype(int), [width-1, height-1])
        if np.any(high < low):
            continue
        x0, y0 = triangle[0]
        x1, y1 = triangle[1]
        x2, y2 = triangle[2]
        denominator = (y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
        if abs(denominator) < 1e-8:
            continue
        yy, xx = np.mgrid[low[1]:high[1]+1, low[0]:high[0]+1]
        a = ((y1-y2)*(xx-x2)+(x2-x1)*(yy-y2))/denominator
        b = ((y2-y0)*(xx-x2)+(x0-x2)*(yy-y2))/denominator
        c = 1-a-b
        inside = (a >= 0) & (b >= 0) & (c >= 0)
        pixel_depth = 1/np.maximum(a/z[face[0]]+b/z[face[1]]+c/z[face[2]], 1e-8)
        region = depth[low[1]:high[1]+1, low[0]:high[0]+1]
        valid = inside & (pixel_depth < region)
        region[valid] = pixel_depth[valid]
        rgb_region = image[low[1]:high[1]+1, low[0]:high[0]+1]
        rgb_region[valid] = np.mean(colors[face], axis=0).astype(np.uint8)
    depth[~np.isfinite(depth)] = 0
    return depth, image


def reprojection_pairs(camera, points, pixels, confidence):
    """Corresponding measured and projected pixels within the original RGB frame."""
    size = np.array([camera.intrinsics['width'], camera.intrinsics['height']])
    valid = (confidence > .1) & np.isfinite(points).all(axis=1) & np.isfinite(pixels).all(axis=1)
    valid &= ((pixels >= 0) & (pixels < size)).all(axis=1)
    projected, depth = camera.project(points[valid])
    front = (depth > .005) & np.isfinite(projected).all(axis=1)
    return projected[front], pixels[valid][front]


def compare(view, mask, vertices, faces, colors=None, occluders=None, reprojection=None):
    predicted, model_rgb = rasterize(view['camera'], vertices, faces, colors)
    observed = view['depth']
    visible = predicted > 0
    actual = mask.astype(bool)
    # Depth in the target mask is evidence about fit, even if the model is behind it.
    foreground = (~actual) & (observed > .02) & (predicted > observed+.015)
    if occluders is not None:
        foreground |= np.asarray(occluders, bool)
    visible &= ~foreground
    actual &= ~foreground
    union = visible | actual
    intersection = visible & actual
    valid_depth = intersection & (observed > .02)
    delta = np.abs(predicted-observed)
    kernel = np.ones((3, 3), np.uint8)
    observed_edge = actual & ~cv2.erode(actual.astype(np.uint8), kernel).astype(bool)
    model_edge = visible & ~cv2.erode(visible.astype(np.uint8), kernel).astype(bool)
    metrics = {'silhouette_iou': float(intersection.sum()/union.sum()) if union.any() else None,
               'silhouette_observed_pixels': int(actual.sum()), 'silhouette_projected_pixels': int(visible.sum()),
               'contour_mean_px': None, 'contour_p95_px': None,
               'depth_pixels': int(valid_depth.sum()),
               'depth_median_mm': float(np.median(delta[valid_depth])*1000) if valid_depth.any() else None,
               'depth_rmse_mm': float(np.sqrt(np.mean(delta[valid_depth]**2))*1000) if valid_depth.any() else None}
    if observed_edge.any() and model_edge.any():
        to_observed = cv2.distanceTransform((~observed_edge).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        to_model = cv2.distanceTransform((~model_edge).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        distances = np.r_[to_observed[model_edge], to_model[observed_edge]]
        metrics.update(contour_mean_px=float(distances.mean()), contour_p95_px=float(np.percentile(distances, 95)))

    overlay = view['rgb'].copy()
    overlay[intersection] = (.83*overlay[intersection]+.17*model_rgb[intersection]).astype(np.uint8)
    for difference, color in ((actual & ~visible, (47, 222, 241)), (visible & ~actual, (250, 107, 180))):
        overlay[difference] = (.64*overlay[difference]+.36*np.asarray(color)).astype(np.uint8)
    overlay[observed_edge] = (47, 222, 241)
    overlay[model_edge] = (250, 107, 180)
    overlay[observed_edge & model_edge] = (244, 247, 255)

    metrics.update(reprojection_count=0, reprojection_rmse_px=None, reprojection_median_px=None,
                   reprojection_p95_px=None)
    if reprojection is not None and len(reprojection[0]):
        projected, measured = reprojection
        error = np.linalg.norm(projected-measured, axis=1)
        metrics.update(reprojection_count=len(error), reprojection_rmse_px=float(np.sqrt(np.mean(error**2))),
                       reprojection_median_px=float(np.median(error)),
                       reprojection_p95_px=float(np.percentile(error, 95)))
        order = np.argsort(error)
        shown = order[np.linspace(0, len(order)-1, min(32, len(order)), dtype=int)]
        # The outlined endpoint is the projection, the filled one is the observation.
        limit = 4*max(overlay.shape[:2])
        for i in shown:
            start = tuple(np.rint(np.clip(projected[i], -limit, limit)).astype(int))
            end = tuple(np.rint(measured[i]).astype(int))
            cv2.line(overlay, start, end, (24, 14, 4), 3, cv2.LINE_AA)
            cv2.arrowedLine(overlay, start, end, (255, 211, 91), 1, cv2.LINE_AA, tipLength=.23)
            cv2.circle(overlay, start, 3, (255, 211, 91), 1, cv2.LINE_AA)
            cv2.circle(overlay, end, 2, (255, 211, 91), -1, cv2.LINE_AA)
    heat = cv2.applyColorMap(np.minimum(delta/.03*255, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    residual = np.full_like(overlay, 12)
    residual[valid_depth] = heat[valid_depth]
    return metrics, overlay, residual
