"""Pastes the original pixels back outside the mask, so the face is exactly the one in the photo.
Use: python composite.py original.png result.png mask.png out.png   (white in the mask = use the result)
"""
import sys
from PIL import Image

original, result, mask, out = sys.argv[1:5]
original = Image.open(original).convert('RGB')
result = Image.open(result).convert('RGB').resize(original.size, Image.LANCZOS)
Image.composite(result, original, Image.open(mask).convert('L').resize(original.size)).save(out)
