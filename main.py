import cv2
import mediapipe as mp
import math

cap = cv2.VideoCapture(0)

mpHands = mp.solutions.hands
hands = mpHands.Hands()

mpDraw = mp.solutions.drawing_utils

points = []

while True:

    success, img = cap.read()

    
    img = cv2.flip(img, 1)

    overlay = img.copy()


    cv2.rectangle(overlay, (0, 0), (1280, 720), (0, 0, 0), -1)

    cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:

        for handLms in results.multi_hand_landmarks:

            mpDraw.draw_landmarks(
                img,
                handLms,
                mpHands.HAND_CONNECTIONS
            )

            h, w, c = img.shape

            for id, lm in enumerate(handLms.landmark):

                cx = int(lm.x * w)
                cy = int(lm.y * h)

                if id == 8:

                    cv2.circle(img, (cx, cy), 15, (0, 255, 255), -1)

                    points.append((cx, cy))

                    if len(points) > 50:
                        points.pop(0)

                    for layer in range(3):

                        radius = 50 + layer * 25

                        for angle in range(0, 360, 20):

                            moving_angle = (
                                angle
                                + int(cv2.getTickCount() / 5000000)
                                + layer * 40
                            )
                            px = int(
                                cx
                                + radius
                                * math.cos(math.radians(moving_angle))
                            )

                            py = int(
                                cy
                                + (radius * 0.4)
                                * math.sin(math.radians(moving_angle))
                            )

                            cv2.circle(
                                img,
                                (px, py),
                                3,
                                (255, 255, 255),
                                -1
                            )

                            cv2.line(
                                img,
                                (cx, cy),
                                (px, py),
                                (80, 80, 80),
                                1
                            )

                    cv2.putText(
                        img,
                        f"X:{cx} Y:{cy}",
                        (cx + 20, cy - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )

    for i in range(1, len(points)):

        cv2.line(
            img,
            points[i - 1],
            points[i],
            (255, 255, 255),
            5
        )

    cv2.imshow("HoloGesture 3D", img)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()