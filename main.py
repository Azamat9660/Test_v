import cv2
import datetime
from ultralytics import YOLO
import time
import os

videos = 'vidio'
if not videos:
    os.makedirs(videos)

media_path = 'media'
if not media_path:
    os.makedirs(media_path)

model = YOLO('yolov8n.pt')
cap = cv2.VideoCapture(0)


if not cap:
    print('Камера не работает')
    exit()

classes = ('person', 'car', 'phone')

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_fps = float(cap.get(cv2.CAP_PROP_FPS))

if frame_fps == 0:
    frame_fps = 30.0

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
date_name = datetime.datetime.now().strftime('%d-%m-%Y %H-%M-%S')
video_name = f'{videos}/video_{date_name}.mp4'
out = cv2.VideoWriter(video_name, fourcc, frame_fps, (frame_width, frame_height))


while True:
    fps_start = time.time()
    ret, frame = cap.read()

    if not ret:
        print('Нет доступа')
        break
    result = model(frame, stream=True, conf=0.5)

    for i in result:

        for n in i.boxes:
            cls = int(n.cls[0])
            label = model.names[cls]
            conf = round(float(n.conf[0]), 2)

            if label not in classes:
                continue

            x, y, w, h = map(int, n.xyxy[0])
            cv2.rectangle(frame, (x, y), (w, h), (0, 255, 0), 2)
            cv2.putText(frame, f'{label}, {conf * 100}%', (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        fps_end = time.time()
        fps = 1 / (fps_end - fps_start)

        cv2.putText(frame, 'Teat_v', (210, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f'time: {datetime.datetime.now()}', (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f'FPS{round(fps, 1)}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    out.write(frame)


    key = cv2.waitKey(1) & 0xFF

    if key == ord('e'):
        break
    elif key == ord('v'):

        print(f'Начата запись: {video_name}')


    elif key == ord('s'):
        name = datetime.datetime.now().strftime('%d-%m-%Y_%H-%M-%S')
        filename = f'{media_path}/shot_{name}.jpg'
        cv2.imwrite(filename, frame)
        print(f'Скриншот сохранён: {filename}')
    else:
        cv2.imshow('Video', frame)


cap.release()
out.release()
cv2.destroyAllWindows()


