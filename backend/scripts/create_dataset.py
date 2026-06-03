import os, cv2, numpy as np, shutil

src = "../thermal_dataset_raw"
dst = "../thermal_3class"

os.makedirs(dst, exist_ok=True)

for c in ["healthy","mild","severe"]:
    os.makedirs(os.path.join(dst,c), exist_ok=True)

# healthy
for img in os.listdir(os.path.join(src,"healthy")):
    shutil.copy(os.path.join(src,"healthy",img),
                os.path.join(dst,"healthy",img))

# compute healthy mean
vals = []
for img in os.listdir(os.path.join(src,"healthy")):
    im = cv2.imread(os.path.join(src,"healthy",img),0)
    vals.append(np.mean(im))

mean_h = np.mean(vals)

# split SCM
for img in os.listdir(os.path.join(src,"SCM")):
    im = cv2.imread(os.path.join(src,"SCM",img),0)
    v = np.mean(im)

    label = "mild" if v < mean_h*1.05 else "severe"

    shutil.copy(os.path.join(src,"SCM",img),
                os.path.join(dst,label,img))

print("Dataset ready")