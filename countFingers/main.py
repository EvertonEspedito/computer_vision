import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

def dedos_levantados(hand_landmarks, lado):
    dedos = []

    # Polegar
    if lado == "Right":
        dedos.append(hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x)
    else:
        dedos.append(hand_landmarks.landmark[4].x > hand_landmarks.landmark[3].x)

    # Outros dedos
    for tip in [8, 12, 16, 20]:
        dedos.append(
            hand_landmarks.landmark[tip].y <
            hand_landmarks.landmark[tip - 2].y
        )

    return dedos  # [polegar, indicador, medio, anelar, mindinho]

def reconhecer_letra(dedos):
    if dedos == [False, False, False, False, False]:
        return "A"
    if dedos == [False, True, True, True, True]:
        return "B"
    if dedos == [False, True, False, False, False]:
        return "D"
    if dedos == [True, False, False, False, True]:
        return "Y"
    if dedos == [True, True, False, False, False]:
        return "L"
    if dedos == [False, True, True, False, False]:
        return "V"
    if dedos == [False, False, False, False, True]:
        return "I"
 
    return "?"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks and results.multi_handedness:
        for lm, handedness in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):
            lado = handedness.classification[0].label
            dedos = dedos_levantados(lm, lado)
            letra = reconhecer_letra(dedos)

            mp_draw.draw_landmarks(
                frame,
                lm,
                mp_hands.HAND_CONNECTIONS
            )

            h, w, _ = frame.shape
            x = int(lm.landmark[0].x * w)
            y = int(lm.landmark[0].y * h)

            cv2.putText(
                frame,
                f"Letra: {letra}",
                (x - 40, y - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

    cv2.imshow("Alfabeto com Gestos", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
