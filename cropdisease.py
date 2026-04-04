import os
import cv2
import numpy as np
import pandas as pd
import joblib

from skimage.feature import graycomatrix, graycoprops
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split



def extractfeatures(img_path):
    img = cv2.imread(img_path)
    if img is None:
        print("Skipping:", img_path)
        return None

    #resize
    img = cv2.resize(img, (128, 128))

    #removing background
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # range for green color
    lower_green = np.array([25, 40, 40])
    upper_green = np.array([85, 255, 255])

    mask = cv2.inRange(hsv, lower_green, upper_green)

    # clean mask(remove noise)
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # apply mask
    leaf = cv2.bitwise_and(img, img, mask=mask)

    # ---------- PREPROCESS ----------
    gray = cv2.cvtColor(leaf, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # ---------- FEATURE EXTRACTION ----------

    # consider only masked pixels
    mask_indices = mask > 0

    if np.sum(mask_indices) == 0:
        return None  # skip if no leaf detected

    # 1. COLOR FEATURES (only leaf area)
    mean_r = np.mean(img[:, :, 2][mask_indices])
    mean_g = np.mean(img[:, :, 1][mask_indices])
    mean_b = np.mean(img[:, :, 0][mask_indices])

    # 2. TEXTURE FEATURES (GLCM)
    glcm = graycomatrix(blur, [1], [0], 256, symmetric=True, normed=True)

    contrast = graycoprops(glcm, 'contrast')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]

    # 3. DISEASE AREA (only leaf)
    _, thresh = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    infected_area = cv2.countNonZero(thresh & mask)
    total_area = np.sum(mask_indices)

    ratio = infected_area / total_area

    return [
        mean_r, mean_g, mean_b,
        contrast, energy, homogeneity,
        ratio
    ]



def generatecsvdisease(DATASET_PATH):
    data = []
    labels = []
    for folder in os.listdir(DATASET_PATH):

        folder_path = os.path.join(DATASET_PATH, folder)
        print("Processing:", folder)

        for img_name in os.listdir(folder_path):

            img_path = os.path.join(folder_path, img_name)
            features=extractfeatures(img_path)
        
            if features is None:
                continue 
            
            data.append(features)
            labels.append(folder)


    columns = [
    "mean_R", "mean_G", "mean_B",
    "contrast", "energy", "homogeneity",
    "disease_ratio"
    ]

    df = pd.DataFrame(data, columns=columns)
    df["label"] = labels


    df.to_csv(DATASET_PATH+".csv", index=False)
    print("\n✅ CSV file created")
    print("Total samples:", len(df))





def generatecsvcrop(crops):

    data = []
    labels = []

    
    for crop in crops:

        crop_path = crop

        if not os.path.isdir(crop_path):
            continue

        print("Processing crop:", crop)

        
        for disease_folder in os.listdir(crop_path):

            disease_path = os.path.join(crop_path, disease_folder)

            if not os.path.isdir(disease_path):
                continue

            # Loop through images
            for img_name in os.listdir(disease_path):

                img_path = os.path.join(disease_path, img_name)

                features = extractfeatures(img_path)

                if features is None:
                    continue

                data.append(features)

            
                labels.append(crop.lower())


    
    columns = [
        "mean_R", "mean_G", "mean_B",
        "contrast", "energy", "homogeneity",
        "disease_ratio"
    ]

    df = pd.DataFrame(data, columns=columns)
    df["label"] = labels

    
    df.to_csv("crops.csv", index=False)

    print("\n✅ CSV file created: crops.csv")
    print("Total samples:", len(df))



def traincropmodel():
    df=pd.read_csv("crops.csv")
    x=df.drop("label",axis=1)
    y=df["label"]

    xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.2)

    model=RandomForestClassifier(n_estimators=100)
    model.fit(xtrain,ytrain)
    ypred=model.predict(xtest)
    print(accuracy_score(ypred,ytest))

    joblib.dump(model,"cropmodel.pk1")


def predictcrop(imgpath):
    model=joblib.load("cropmodel.pk1")
    features=extractfeatures(imgpath)
    x=[features]
    y=model.predict(x)
    return y[0]  
    
    

def traindiseasemodel():
    corn=pd.read_csv("corn.csv")
    potato=pd.read_csv("potato.csv")
    tomato=pd.read_csv("tomato.csv")
    
    cornx=corn.drop("label",axis=1)
    corny=corn["label"]

    tomatox=tomato.drop("label",axis=1)
    tomatoy=tomato["label"]


    potatox=potato.drop("label",axis=1)
    potatoy=potato["label"]

    cornxtrain,cornxtest,cornytrain,cornytest=train_test_split(cornx,corny,test_size=0.2)
    tomatoxtrain,tomatoxtest,tomatoytrain,tomatoytest=train_test_split(tomatox,tomatoy,test_size=0.2)
    potatoxtrain,potatoxtest,potatoytrain,potatoytest=train_test_split(potatox,potatoy,test_size=0.2)

    tommodel=RandomForestClassifier(n_estimators=100)
    tommodel.fit(tomatoxtrain,tomatoytrain)
    tomypred=tommodel.predict(tomatoxtest)

    cornmodel=RandomForestClassifier(n_estimators=100)
    cornmodel.fit(cornxtrain,cornytrain)
    cornypred=cornmodel.predict(cornxtest)

    potmodel=RandomForestClassifier(n_estimators=100)
    potmodel.fit(potatoxtrain,potatoytrain)
    potypred=potmodel.predict(potatoxtest)

    
    print(accuracy_score(tomypred,tomatoytest))
    print(accuracy_score(cornypred,cornytest))
    print(accuracy_score(potypred,potatoytest))
    
    joblib.dump(tommodel,"tomato.pk1")
    joblib.dump(potmodel,"potato.pk1")
    joblib.dump(cornmodel,"corn.pk1")



def predictdisease(imgpath):
    crop=predictcrop(imgpath)
    model=joblib.load(crop+".pk1")
    x=[extractfeatures(imgpath)]
    y=model.predict(x)
    return y[0]



def main():
    generatecsvdisease("corn")
    generatecsvdisease("potato")
    generatecsvdisease("tomato")

    generatecsvcrop(["corn","potato","tomato"])

    traincropmodel()

    traindiseasemodel()

    #for making predictions
    #predictdisease(<imgpath>)
