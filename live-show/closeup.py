"""Makes sharp waist-up scenes: the edited clothes, with the real head from the full-resolution photo put back on top.
Use: python closeup.py original.jpg small_photo.png scene.png out.png
"""
import sys
import cv2, numpy as np
from PIL import Image, ImageOps

orig, small, scene, out = sys.argv[1:5]
rgb = lambda p: np.array(ImageOps.exif_transpose(Image.open(p)).convert('RGB'))
O, A, B = rgb(orig), rgb(small), rgb(scene)
# Find how the small working copy sits inside the original photo.
work = min(1.0, 2400 / max(O.shape[:2])); o = cv2.resize(O, None, fx=work, fy=work, interpolation=cv2.INTER_AREA)
sift = cv2.SIFT_create(6000); ka, da = sift.detectAndCompute(cv2.cvtColor(A, 7), None); ko, do = sift.detectAndCompute(cv2.cvtColor(o, 7), None)
good = [m for m, n in cv2.BFMatcher().knnMatch(da, do, k=2) if m.distance < 0.7 * n.distance]
M, inl = cv2.estimateAffinePartial2D(np.float32([ka[m.queryIdx].pt for m in good]), np.float32([ko[m.trainIdx].pt for m in good]), ransacReprojThreshold=2)
M = M / work
print('original', O.shape[1], 'x', O.shape[0], '| matches', int(inl.sum()), '| original pixels per working pixel %.2f' % np.hypot(M[0, 0], M[1, 0]))
# Waist-up window in working-copy coordinates, 9:16.
x, y, w = 218, 34, 378; h = w * 1024 / 576; Z = 2
W, H = 576 * Z, 1024 * Z
toA = np.array([[w / W, 0, x], [0, h / H, y]], np.float64)
toO = M @ np.vstack([toA, [0, 0, 1]])
near = cv2.warpAffine(B, toA, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
real = cv2.warpAffine(O, toO, (W, H), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP) if np.hypot(*toO[:, 0]) <= 1 else cv2.warpAffine(cv2.GaussianBlur(O, (0, 0), np.hypot(*toO[:, 0]) / 2), toO, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
# Real pixels wherever the edit left the photo alone.
diff = cv2.GaussianBlur(np.abs(cv2.warpAffine(A, toA, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP).astype(np.float32) - near).max(2), (0, 0), 6)
keep = cv2.erode((diff < 6).astype(np.uint8), np.ones((25, 25), np.uint8)); keep = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 8)[..., None]
res = real * keep + near * (1 - keep)
Image.fromarray(res.clip(0, 255).astype(np.uint8)).resize((576, 1024), Image.LANCZOS).save(out)
print('real pixels kept: %.0f%%' % (keep.mean() * 100))
