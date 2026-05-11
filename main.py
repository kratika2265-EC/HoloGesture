import cv2
import mediapipe as mp
import math

# Start webcam
cap = cv2.VideoCapture(0)

# MediaPipe setup
mpHands = mp.solutions.hands
hands = mpHands.Hands()

# Drawing utility
mpDraw = mp.solutions.drawing_utils

# Store motion trail points
points = []

while True:

    # Read webcam frame
    success, img = cap.read()

    # Mirror effect
    img = cv2.flip(img, 1)

    # Create dark overlay
    overlay = img.copy()

    # Dark transparent background
    cv2.rectangle(overlay, (0, 0), (1280, 720), (0, 0, 0), -1)

    # Blend overlay
    cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)

    # Convert to RGB
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Process hand tracking
    results = hands.process(imgRGB)

    # If hand detected
    if results.multi_hand_landmarks:

        for handLms in results.multi_hand_landmarks:

            # Draw hand landmarks
            mpDraw.draw_landmarks(
                img,
                handLms,
                mpHands.HAND_CONNECTIONS
            )

            # Get dimensions
            h, w, c = img.shape

            # Loop through landmarks
            for id, lm in enumerate(handLms.landmark):

                # Convert coordinates
                cx = int(lm.x * w)
                cy = int(lm.y * h)

                # Index fingertip
                if id == 8:

                    # Main fingertip circle
                    cv2.circle(img, (cx, cy), 15, (0, 255, 255), -1)

                    # Save trail points
                    points.append((cx, cy))

                    # Limit trail length
                    if len(points) > 50:
                        points.pop(0)

                    # 3D orbit illusion
                    for layer in range(3):

                        radius = 50 + layer * 25

                        for angle in range(0, 360, 20):

                            # Rotation animation
                            moving_angle = (
                                angle
                                + int(cv2.getTickCount() / 5000000)
                                + layer * 40
                            )

                            # Orbit coordinates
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

                            # Draw orbit particles
                            cv2.circle(
                                img,
                                (px, py),
                                3,
                                (255, 255, 255),
                                -1
                            )

                            # Connect lines
                            cv2.line(
                                img,
                                (cx, cy),
                                (px, py),
                                (80, 80, 80),
                                1
                            )

                    # Floating coordinates
                    cv2.putText(
                        img,
                        f"X:{cx} Y:{cy}",
                        (cx + 20, cy - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )

    # Draw motion trail
    for i in range(1, len(points)):

        cv2.line(
            img,
            points[i - 1],
            points[i],
            (255, 255, 255),
            5
        )

    # Show window
    cv2.imshow("HoloGesture 3D", img)

    # Quit on q
    if cv2.waitKey(1) == ord('q'):
        break

# Release webcam
cap.release()
cv2.destroyAllWindows()