import cv2
import os
import numpy

haar=r'C:\Users\shuvo\OneDrive\Documents\Aurin - Home\Python classes\practice\Open CV\cw\cw8,9\haarcascade_frontalface_default.xml'
datasets=r'C:\Users\shuvo\OneDrive\Documents\Aurin - Home\Python classes\practice\Open CV\cw\cw8,9\images'
images=[]
labels=[]
names={}
id=0
for subdir,dir,files in os.walk(datasets):
    for subdir in dir:
        names[id]=subdir
        folder=os.path.join(datasets,subdir)
        for i in os.listdir(folder):
            path=folder+'/'+i
            print(path)
            img=cv2.imread(path,0)
            images.append(img)
            labels.append(id)
        id+=1
images=numpy.array(images)
labels=numpy.array(labels)
model=cv2.face.LBPHFaceRecognizer_create()
model.train(images,labels)

fcc=cv2.CascadeClassifier(haar)
webcam=cv2.VideoCapture(0)
while True:
    boolvalue,img=webcam.read()
    img_gray=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face=fcc.detectMultiScale(img_gray,1.2,5)
    for x,y,w,h in face:
        cv2.rectangle(img,(x,y),((x+w),(y+h)),(255,0,0),3)
        cropped_img=img_gray[y:y+h,x:x+w]
        resized_img=cv2.resize(cropped_img,(200,200))
        predicted=model.predict(resized_img)
        print(predicted)
        print(predicted[0])
        print(names[predicted[0]])
        if predicted[1]<120:
            cv2.rectangle(img,(x,y),(x+w,y+h),(0,0,255),3)
            cv2.putText(img,'%s'%predicted[0],(x,y),cv2.FONT_HERSHEY_COMPLEX,3,(0,0,255))
        else:
            cv2.putText(img, 'Not recognised', (x,y), cv2.FONT_HERSHEY_COMPLEX,1,(0,0,255))
    cv2.imshow('Image', img)
    key=cv2.waitKey(10)
    if key==27:
        break