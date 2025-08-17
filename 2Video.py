import cv2
from ultralytics import YOLOE

# Preview toggle
preview = True  # Set to False to disable live display


# Load the YOLOE model
# model = YOLOE("yoloe-11s-seg-pf.pt")
model = YOLOE("yoloe-11l-seg-pf.pt")


# model = YOLOE("yoloe-11m-seg.pt")
# classes = ["person", "car", "dog", "minivan", "van", "bird", "kite"]
# classes = ["person walking", "ballon in sunset", "kite in sunset", "car tyre", "wheels", "tyre"]
# model.set_classes(classes, model.get_text_pe(classes))

# Open input video
video_path = "test.mp4"
cap = cv2.VideoCapture(video_path)

# Get video properties
fps = cap.get(cv2.CAP_PROP_FPS)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Define output video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("output_skipped_persistent.mp4", fourcc, fps, (width, height))

frame_skip = 5  # Process every 5th frame
frame_id = 0

# Cache to hold last detection
last_boxes = []
last_classes = []

while cap.isOpened():
	ret, frame = cap.read()
	if not ret:
		break

	if frame_id % frame_skip == 0:
		# Run detection
		results = model.predict(source=frame, show=False, show_conf=False)
		last_boxes = []
		last_classes = []

		for r in results:
			boxes = r.boxes.xyxy.cpu().tolist()
			cls = r.boxes.cls.cpu().tolist()
			for b, c in zip(boxes, cls):
				last_boxes.append(b)
				last_classes.append(int(c))

	# Draw last detected boxes on current frame
	for b, c in zip(last_boxes, last_classes):
		x1, y1, x2, y2 = map(int, b)
		label = model.names[c]
		cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
		cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
					0.6, (0, 255, 0), 2)

	# Optional live preview
	if preview:
		cv2.imshow("Preview", frame)
		if cv2.waitKey(1) & 0xFF == ord('q'):
			break

	# Write frame to output video
	out.write(frame)
	frame_id += 1

cap.release()
out.release()
cv2.destroyAllWindows()
