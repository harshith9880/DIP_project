import cv2
import traceback
from pipeline import run_pipeline
from core.ai_labeler import label_regions
from dotenv import load_dotenv

load_dotenv()

import numpy as np

img = np.zeros((300, 300, 3), dtype=np.uint8)
cv2.rectangle(img, (20, 20), (280, 280), (255, 255, 255), -1)

from core.preprocessor import preprocess
from core.segmentor import floodfill_regions
prep = preprocess(img)
masks = floodfill_regions(prep["binary"])

try:
    labels = label_regions(img, masks, debug=True)
    with open("debug_ai.txt", "w") as f:
        f.write("LABELS:\n" + str(labels))
except Exception as e:
    with open("debug_ai.txt", "w") as f:
        f.write("OUTER EXCEPTION:\n" + traceback.format_exc())
