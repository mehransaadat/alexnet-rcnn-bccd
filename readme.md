# Blood Cell Detection with a Simplified R-CNN  
(Selective Search + AlexNet Features + Linear SVMs)

This project is an **educational, from-scratch implementation** of the classic **R-CNN** pipeline (2014 style) for detecting and localizing three types of blood cells in microscopic images:

- Red Blood Cells (**RBC**)
- White Blood Cells (**WBC**)
- Platelets

**High-level pipeline:**  
Selective Search → Region cropping → AlexNet convolutional features → One-vs-Rest linear classifiers (SGD SVM) → visualization

**Dataset:** BCCD (Blood Cell Count and Detection)  
**Implementation date range:** 2024–2026

---

## Main Features

- The automatic download of BCCD is available
- Region proposals that were generated via graph-based segmentation using Felzenszwalb's method
- Deep features from pre-trained AlexNet are extracted using only conv layers
- Using a Linear SVM Approximation, One vs Rest Classification is done with SGDClassifier (or Linear SVM)
- Accuracy & Hinge-loss monitoring for incremental training is done through multi-epoch training
- Simple visualisation of inference with score thresholding
- No NMS; there are no real bounding boxes (placeholders only).

---

## Dataset – BCCD

- Repository: https://github.com/Shenggan/BCCD_Dataset
- ~410 images
- Pascal VOC style annotations (XML files)

| Class      | Label | Approximate frequency | Notes                              |
|------------|-------|------------------------|------------------------------------|
| Background | 0     | —                      | Negative proposals                 |
| RBC        | 1     | ~70–80%                | Most frequent, small & numerous    |
| WBC        | 2     | ~10–15%                | Larger, fewer instances            |
| Platelets  | 3     | ~5–10%                 | Very small, scattered              |

---


---

## Requirements

```bash
pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -q scikit-image scikit-learn opencv-python pillow tqdm matplotlib
```

## Key Code Sections Explained
### 1. Automatic Dataset Download
```
DATASET_URL = "https://github.com/Shenggan/BCCD_Dataset/archive/refs/heads/master.zip"
if not os.path.exists("BCCD_Dataset"):
    print("Downloading BCCD dataset...")
    urllib.request.urlretrieve(DATASET_URL, "bccd.zip")
    with zipfile.ZipFile("bccd.zip", 'r') as zip_ref:
        zip_ref.extractall(".")
    os.rename("BCCD_Dataset-master", "BCCD_Dataset")
    os.remove("bccd.zip")
```
Downloads and extracts the dataset only if the folder does not already exist. Renames the extracted folder to a clean name.

## 2. IoU Calculation
```
def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou
```
Standard IoU function used to decide whether a region proposal should be labeled as positive (same class) or background.
## 3. XML Annotation Parsing
```
def parse_xml(xml_path):
    if not os.path.exists(xml_path):
        return np.array([]), np.array([])
    tree = ET.parse(xml_path)
    root = tree.getroot()
    boxes, labels = [], []
    for obj in root.findall('object'):
        name = obj.find('name').text.strip()
        if name == 'RBC':   cls = 1
        elif name == 'WBC': cls = 2
        elif name == 'Platelets': cls = 3
        else: continue
        bndbox = obj.find('bndbox')
        xmin = float(bndbox.find('xmin').text)
        ymin = float(bndbox.find('ymin').text)
        xmax = float(bndbox.find('xmax').text)
        ymax = float(bndbox.find('ymax').text)
        boxes.append([xmin, ymin, xmax, ymax])
        labels.append(cls)
    return np.array(boxes), np.array(labels)
```
Reads Pascal VOC XML files and extracts ground-truth bounding boxes + class labels. Maps class names to integers.

## 4. Region Proposal Generation (Selective Search approximation)
```
def get_proposals(img_cv, max_proposals=300):
    segments = felzenszwalb(img_cv, scale=500, sigma=0.9, min_size=50)
    props = regionprops(segments)
    proposals = [[minc, minr, maxc, maxr] for minr, minc, maxr, maxc in (p.bbox for p in props)]
    proposals = sorted(proposals, key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True)
    return proposals[:max_proposals]
```
Uses Felzenszwalb segmentation + regionprops to generate candidate regions. Sorts by area (largest first) and keeps top proposals. This is a very simplified / fast approximation of Selective Search.
## 5. Feature Extraction with AlexNet
```
transform = T.Compose([
    T.Resize((227, 227)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

alexnet = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1).to(DEVICE)
alexnet.eval()
feature_extractor = nn.Sequential(*list(alexnet.features.children())[:13])

def extract_features(crop_pil):
    img_tensor = transform(crop_pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feat = feature_extractor(img_tensor)
        return torch.flatten(feat, start_dim=1).cpu().numpy()
```
* Crops → resizes to 227×227 (AlexNet input size)
* Normalizes with ImageNet statistics
* Extracts features from conv layers only → flattened 6×6×256 = 9216-dimensional vector

## 6. Training Data Collection (Positive / Negative mining)
```
for prop in proposals:
    x1, y1, x2, y2 = map(int, prop)
    if x2 - x1 < 20 or y2 - y1 < 20: continue
    crop = img_pil.crop((x1, y1, x2, y2))
    feat = extract_features(crop)

    best_iou, best_cls = 0, 0
    for gt_box, gt_cls in zip(gt_boxes, gt_labels):
        iou = compute_iou(np.array(prop), gt_box)
        if iou > best_iou:
            best_iou = iou
            best_cls = gt_cls

    label = best_cls if best_iou >= 0.5 else (0 if best_iou < 0.3 else None)
    if label is not None:
        X_train.append(feat[0])
        y_train.append(label)
```
Classic R-CNN positive/negative example mining:

* IoU ≥ 0.5 → positive (same class as best GT)
* IoU < 0.3 → background (class 0)
* 0.3 ≤ IoU < 0.5 → ignored (simple version of hard-example filtering)

## 7. Multi-epoch SVM Training (One-vs-Rest)
```
for cls in [1, 2, 3]:
    y_bin = (y_train == cls).astype(int)
    svm = SGDClassifier(loss='hinge', alpha=0.001, random_state=42, warm_start=True)
    for epoch in tqdm(range(NUM_EPOCHS)):
        svm.partial_fit(X_scaled, y_bin, classes=[0, 1])
        # compute accuracy & hinge loss on training set
```
Trains one binary linear classifier per class using hinge loss (≈ SVM).
Uses `warm_start=True` + `partial_fit` for multi-epoch training and progress monitoring.
## 8. Inference & Visualization
```
def detect_image(img_name, score_thresh=0.55):
    # generate proposals → extract features → get scores from each SVM
    scores = {cls: svm.decision_function([feat])[0] for cls, svm in svms.items()}
    best_cls = max(scores, key=scores.get)
    best_score = scores[best_cls]

    if best_score > score_thresh:
        # draw red rectangle + label + score
        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, linewidth=3, edgecolor='red', facecolor='none')
        ax.text(x1, y1-10, f"{class_names.get(best_cls, '?')} {best_score:.2f}", ...)
```
Runs the full detection pipeline on a test image and visualizes high-confidence detections.

## Key Limitations:


* Lack of Non-Maximum Suppression (allows many overlapping boxes)
* Lack of real bounding-box regression
* Inference speed is very slow (hundreds of crops and hundreds of forward passes)
* Only 80 training images so there is a significant chance of overfitting
* Extractors are frozen; no way to fine-tune the extractor
## Suggested improvements – in priority order:  
- Re-establish NMS post-processing.  
- Train a separate 
   bounding box regressor for each class.  
- Replace Selective Search Region Proposal Network technology (e.g., Faster R-CNN) with a Region Proposal Network.   
- Fine-tune or switch from AlexNet; use ResNet-v50, ConvNeXt, or similar architectures instead.  
 - Upgrade to modern one-stage/two-stage detector implementations (YOLOv8, RT-DETR, DINO, etc.).

## Try it yourself on Google Colab (no installation needed!)

Run the entire project in your browser with free GPU acceleration:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1_bnuS0ZoQhe11Yi1sjX_tWI4qILQp0Em?usp=sharing)

**Quick steps in Colab:**
1. Click the badge above
2. Connect to a runtime (Runtime → Change runtime type → GPU recommended)
3. Run all cells sequentially (Runtime → Run all)
4. The dataset downloads automatically, training starts, and detection results appear at the end.