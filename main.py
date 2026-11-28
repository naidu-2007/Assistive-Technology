import cv2
import numpy as np
import time
from gpiozero import OutputDevice

YOLO_WEIGHTS = "yolov3.weights"
YOLO_CONFIG = "yolov3.cfg"
COCO_NAMES = "coco.names"

INPUT_WIDTH = 416
INPUT_HEIGHT = 416

CONFIDENCE_THRESHOLD = 0.5
NMS_THRESHOLD = 0.4

HAPTIC_MODE_ON = True
DISTANCE_THRESHOLD = 40.5

LEFT_MOTOR_GPIO = 17
RIGHT_MOTOR_GPIO = 27

left_motor = None
right_motor = None


def load_class_labels(names_path):
    with open(names_path, "r") as f:
        classes = [line.strip() for line in f.readlines()]
    return classes


def initialize_yolo(weights_path, config_path):
    net = cv2.dnn.readNetFromDarknet(config_path, weights_path)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net


def get_output_layer_names(net):
    layer_names = net.getLayerNames()
    return [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]


def estimate_distance_to_object(box, frame_height):
    _, y, _, h = box
    if h == 0:
        return 9999.0
    relative_height = h / float(frame_height)
    distance = 2.0 / (relative_height + 1e-6)
    return distance


def get_region(x_center, frame_width):
    third = frame_width / 3
    if x_center < third:
        return "LEFT"
    elif x_center < 2 * third:
        return "CENTER"
    else:
        return "RIGHT"


def decide_navigation_direction(obstacle_regions):
    if not obstacle_regions:
        return "CLEAR"

    if "CENTER" in obstacle_regions:
        if "LEFT" in obstacle_regions and "RIGHT" in obstacle_regions:
            return "STOP"
        elif "LEFT" in obstacle_regions:
            return "MOVE_RIGHT"
        elif "RIGHT" in obstacle_regions:
            return "MOVE_LEFT"
        else:
            return "MOVE_RIGHT"

    if "LEFT" in obstacle_regions and "RIGHT" not in obstacle_regions:
        return "MOVE_RIGHT"
    if "RIGHT" in obstacle_regions and "LEFT" not in obstacle_regions:
        return "MOVE_LEFT"

    return "CLEAR"


def initialize_haptic_module():
    global left_motor, right_motor
    left_motor = OutputDevice(LEFT_MOTOR_GPIO, active_high=True, initial_value=False)
    right_motor = OutputDevice(RIGHT_MOTOR_GPIO, active_high=True, initial_value=False)


def trigger_haptic_feedback(command):
    if left_motor is None or right_motor is None:
        return

    left_motor.off()
    right_motor.off()

    if command == "STOP":
        left_motor.on()
        right_motor.on()
        print("[HAPTIC] Strong vibration: STOP — obstacle ahead!")
    elif command == "MOVE_LEFT":
        left_motor.on()
        print("[HAPTIC] Vibrate LEFT side: move left.")
    elif command == "MOVE_RIGHT":
        right_motor.on()
        print("[HAPTIC] Vibrate RIGHT side: move right.")
    elif command == "CLEAR":
        pass
    else:
        print("[HAPTIC] Unknown command:", command)


def cleanup_haptic_module():
    global left_motor, right_motor
    if left_motor is not None:
        left_motor.off()
        left_motor.close()
        left_motor = None
    if right_motor is not None:
        right_motor.off()
        right_motor.close()
        right_motor = None


def main():
    cap = None
    haptic_initialized = False

    try:
        print("[INFO] Loading YOLO model...")
        net = initialize_yolo(YOLO_WEIGHTS, YOLO_CONFIG)
        classes = load_class_labels(COCO_NAMES)
        output_layer_names = get_output_layer_names(net)

        print("[INFO] Initializing haptic module...")
        if HAPTIC_MODE_ON:
            initialize_haptic_module()
            haptic_initialized = True

        print("[INFO] Starting camera...")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[ERROR] Could not open camera.")
            return

        start_time = time.time()
        print("[INFO] Press 'q' to stop.")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARNING] Failed to grab frame, skipping...")
                continue

            frame_height, frame_width = frame.shape[:2]

            blob = cv2.dnn.blobFromImage(
                frame,
                scalefactor=1 / 255.0,
                size=(INPUT_WIDTH, INPUT_HEIGHT),
                swapRB=True,
                crop=False
            )
            net.setInput(blob)
            layer_outputs = net.forward(output_layer_names)

            boxes = []
            confidences = []
            class_ids = []

            for output in layer_outputs:
                for detection in output:
                    scores = detection[5:]
                    class_id = np.argmax(scores)
                    confidence = float(scores[class_id])

                    if confidence >= CONFIDENCE_THRESHOLD:
                        center_x = int(detection[0] * frame_width)
                        center_y = int(detection[1] * frame_height)
                        w = int(detection[2] * frame_width)
                        h = int(detection[3] * frame_height)
                        x = int(center_x - w / 2)
                        y = int(center_y - h / 2)

                        boxes.append([x, y, w, h])
                        confidences.append(confidence)
                        class_ids.append(class_id)

            idxs = cv2.dnn.NMSBoxes(
                boxes,
                confidences,
                CONFIDENCE_THRESHOLD,
                NMS_THRESHOLD
            )

            danger_regions = set()
            if len(idxs) > 0:
                for i in idxs.flatten():
                    x, y, w, h = boxes[i]
                    confidence = confidences[i]
                    class_id = class_ids[i]
                    class_label = classes[class_id] if class_id < len(classes) else str(class_id)

                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    text = f"{class_label}: {confidence:.2f}"
                    cv2.putText(frame, text, (x, y - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                    distance_to_object = estimate_distance_to_object(
                        (x, y, w, h),
                        frame_height
                    )
                    x_center = x + w / 2

                    if distance_to_object < DISTANCE_THRESHOLD:
                        region = get_region(x_center, frame_width)
                        danger_regions.add(region)

                    cv2.putText(frame, f"D={distance_to_object:.2f}m",
                                (x, y + h + 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

            if HAPTIC_MODE_ON:
                command = decide_navigation_direction(danger_regions)
                trigger_haptic_feedback(command)

            cv2.imshow("YOLO Detection with Haptic Feedback", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[INFO] Stop requested by user.")
                break

        end_time = time.time()
        eTime = end_time - start_time
        print(f"[INFO] Elapsed time: {eTime:.2f} seconds")

    except KeyboardInterrupt:
        print("[INFO] Program interrupted by user.")
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        if haptic_initialized:
            cleanup_haptic_module()
        print("[INFO] Camera released, motors turned off, and resources closed.")


if __name__ == "__main__":
    main()
