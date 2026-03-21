# 🌱 Crop Disease Detection using Machine Learning

## 🚀 Overview
- Machine Learning project to detect **crop diseases** from leaf images  
- Works on: **Tomato, Potato, Corn**  
- Uses **image processing + feature extraction + Random Forest**  
- Focus: identifying disease based on **color, texture, and infected area**

---

## 🧠 Approach
- Input: Leaf image  
- Output: Disease label  

### Steps:
1. Read and resize image (128x128)  
2. Convert image to **HSV color space**  
3. Apply **green mask** to isolate leaf  
4. Remove noise using **morphological operations**  
5. Extract features:
   - Color features (R, G, B mean)
   - Texture features (GLCM → contrast, energy, homogeneity)
   - Disease ratio (infected area / total leaf area)  
6. Store features in CSV  
7. Train model using **RandomForestClassifier**

---

## 🛠️ Tech Stack
- Python  
- OpenCV (cv2)  
- NumPy, Pandas  
- scikit-learn  
- skimage (GLCM features)

---

## 📂 Dataset Structure
