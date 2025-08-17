# --- REQUIREMENTS ---
# pip install ultralytics pyqt5 opencv-python numpy

import sys
import os
import cv2
import time
import json
import numpy as np
from datetime import datetime

try:
	from ultralytics import YOLO, YOLOE  # Import both
	from PyQt5.QtCore import Qt, QThread, pyqtSignal, QPointF, QRectF, QSize
	from PyQt5.QtGui import QImage, QFont, QIcon, QColor, QBrush, QPainter, QPen, QPolygonF
	from PyQt5.QtWidgets import (
		QApplication, QWidget, QPushButton, QVBoxLayout, QHBoxLayout,
		QLabel, QFileDialog, QListWidget, QLineEdit, QMessageBox,
		QCheckBox, QTextEdit, QSlider, QGroupBox, QComboBox
	)
	from PyQt5.QtMultimedia import QCamera, QCameraInfo, QVideoProbe
	from PyQt5.QtMultimediaWidgets import QCameraViewfinder
except ImportError as e:
	print(f"Error: A required library is missing. {e}")
	print("Please ensure you have run: pip install ultralytics pyqt5 opencv-python numpy")
	sys.exit(1)


# --- Model Loading Function ---
def load_yolo_model(model_path, target_classes=None):
	"""Load YOLO or YOLOE model with proper configuration"""
	try:
		# Check if it's a YOLOE model
		if "yoloe" in model_path.lower() and "pf.pt" not in model_path.lower():
			model = YOLOE(model_path)
			
			# Configure YOLOE with text embeddings if target classes are provided
			if target_classes and len(target_classes) > 0:
				try:
					embeddings = model.get_text_pe(target_classes)
					model.set_classes(target_classes, embeddings)
					print(f"YOLOE configured with embeddings for: {target_classes}")
				except Exception as e:
					print(f"Warning: Could not configure YOLOE embeddings: {e}")
			
			return model, True  # is_yoloe = True
		else:
			# Standard YOLO model
			model = YOLO(model_path)
			return model, False  # is_yoloe = False
			
	except Exception as e:
		print(f"Model loading error: {e}")
		raise e


# --- Detection Worker Thread ---
class DetectionThread(QThread):
	detections_ready = pyqtSignal(list, QSize)
	stats_update = pyqtSignal(float, int)
	log_message = pyqtSignal(str)

	def __init__(self, model, is_yoloe, target_classes, conf_slider, show_all_chk):
		super().__init__()
		self.model = model
		self.is_yoloe = is_yoloe
		self.target_classes = target_classes
		self.conf_slider = conf_slider
		self.show_all_chk = show_all_chk
		self.frame_to_process = None
		self.running = True
		self.paused = False
		
		# Real-time FPS calculation
		self.fps_time = time.time()
		self.fps_frame_count = 0

	def run(self):
		while self.running:
			if self.paused:
				self.msleep(100)
				continue
			
			if self.frame_to_process is not None:
				q_image = self.frame_to_process
				self.frame_to_process = None

				h, w = q_image.height(), q_image.width()
				if h == 0 or w == 0: 
					continue
			
				try:
					conf_threshold = self.conf_slider.value() / 100.0
					if self.show_all_chk.isChecked():
						conf_threshold = 0.05
					
					# Convert QImage to OpenCV format
					ptr = q_image.bits()
					ptr.setsize(q_image.byteCount())
					arr = np.frombuffer(ptr, np.uint8).reshape((h, w, 4))
					frame = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
					
					# Run inference based on model type
					if self.is_yoloe:
						# YOLOE inference (uses predict method)
						results = self.model.predict(source=frame, verbose=False)
					else:
						# Standard YOLO inference
						results = self.model(frame, conf=conf_threshold, verbose=False)
					
					detections = []
					frame_size = QSize(w, h)

					if results and len(results) > 0:
						result = results[0]
						
						# Check if we have detection results
						if hasattr(result, 'boxes') and result.boxes is not None and len(result.boxes) > 0:
							names = result.names
							boxes = result.boxes
							
							# Check for keypoints (available in pose models)
							has_keypoints = hasattr(result, 'keypoints') and result.keypoints is not None
							
							for i in range(len(boxes)):
								box = boxes[i]
								conf = float(box.conf[0])
								if conf < conf_threshold and not self.show_all_chk.isChecked(): 
									continue

								class_id = int(box.cls[0])
								class_name = names.get(class_id, f"class_{class_id}")
								
								# For YOLOE, check target classes differently
								if self.is_yoloe and self.target_classes:
									is_target = class_name in self.target_classes
								else:
									is_target = class_name in self.target_classes if self.target_classes else True
								
								if is_target:
									x1, y1, x2, y2 = map(float, box.xyxy[0])
									
									# Handle masks safely for segmentation models
									mask_points = None
									if hasattr(result, 'masks') and result.masks is not None:
										try:
											if hasattr(result.masks, 'xy') and i < len(result.masks.xy):
												mask_xy = result.masks.xy[i]
												if mask_xy is not None and len(mask_xy) > 0:
													mask_points = mask_xy
										except Exception as mask_error:
											self.log_message.emit(f"Mask processing error: {mask_error}")
									
									# Handle keypoints for pose models (UPDATED to handle potential extra dimensions)
									keypoints_data = None
									if has_keypoints and i < len(result.keypoints):
										try:
											kp = result.keypoints[i]  # Keypoints for this detection
											if kp is not None:
												# Access the full data tensor (shape: (num_keypoints, 3) with x, y, conf)
												if hasattr(kp, 'data') and kp.data is not None:
													kp_data = kp.data.cpu().numpy()  # Shape: e.g., (17, 3) or (1, 17, 3)
													# Squeeze extra dimensions if present (e.g., from batch)
													if kp_data.ndim == 3:
														kp_data = kp_data.squeeze(0)  # Now (17, 3)
													# Extract xy as list of [x, y], ignoring the 3rd value (conf)
													xy = kp_data[:, :2].tolist()  # List of [x, y]
													# Extract confs separately (flatten to ensure list of floats)
													confs = kp_data[:, 2].flatten().tolist() if kp_data.shape[1] >= 3 else []
												else:
													# Fallback if no 'data' (use xy and conf properties)
													xy_raw = kp.xy.cpu().numpy() if hasattr(kp, 'xy') else np.array([])
													# Squeeze extra dimensions if present
													if xy_raw.ndim == 3:
														xy_raw = xy_raw.squeeze(0)  # Now (17, 2)
													xy = xy_raw[:, :2].tolist() if xy_raw.ndim == 2 else []  # Ensure list of [x, y]
													conf_raw = kp.conf.cpu().numpy() if hasattr(kp, 'conf') else np.array([])
													# Squeeze and flatten conf
													if conf_raw.ndim == 3:
														conf_raw = conf_raw.squeeze(0)
													confs = conf_raw.flatten().tolist()  # List of floats
												
												keypoints_data = {
													"xy": xy,      # List of [x, y] for each keypoint
													"conf": confs  # List of confidence scores (flattened)
												}
										except Exception as kp_error:
											self.log_message.emit(f"Keypoints processing error: {kp_error}")

									detections.append({
										"class_name": class_name,
										"confidence": conf,
										"box": QRectF(x1, y1, x2 - x1, y2 - y1),
										"mask": mask_points,
										"keypoints": keypoints_data,  # Updated keypoints here
										"is_target": is_target
									})

						self.detections_ready.emit(detections, frame_size)

						# Update FPS
						self.fps_frame_count += 1
						current_time = time.time()
						if (current_time - self.fps_time) >= 1.0:
							fps = self.fps_frame_count / (current_time - self.fps_time)
							self.stats_update.emit(fps, len(detections))
							self.fps_time = current_time
							self.fps_frame_count = 0
						
				except Exception as e:
					self.log_message.emit(f"❌ Detection error: {str(e)}")
					continue
			else:
				self.msleep(5)

	def process_frame(self, image):
		if image.format() != QImage.Format_Invalid:
			self.frame_to_process = image.copy()

	def toggle_pause(self):
		self.paused = not self.paused
		status = "paused" if self.paused else "resumed"
		self.log_message.emit(f"Detection {status}")

	def stop(self):
		self.running = False
		self.quit()
		self.wait()

# --- Custom Overlay for Drawing Boxes, Masks, and Keypoints ---
class Overlay(QWidget):
	def __init__(self, parent=None):
		super().__init__(parent)
		self.setAttribute(Qt.WA_TransparentForMouseEvents)
		self.detections = []
		self.frame_size = QSize(1, 1)
		self.show_box_masks = True
		self.show_polygon_masks = True
		self.show_keypoints = True
		# Option to show keypoint labels (add a UI checkbox to toggle if needed)
		self.show_keypoint_labels = False

	def set_box_polygon(self, state: bool):
		self.show_box_masks = state
		self.update()
	
	def set_show_polygon(self, state: bool):
		self.show_polygon_masks = state
		self.update()

	def set_show_keypoints(self, state: bool):
		self.show_keypoints = state
		self.update()

	def set_show_keypoint_labels(self, state: bool):
		self.show_keypoint_labels = state
		self.update()

	def set_detections(self, detections, frame_size):
		self.detections = detections
		self.frame_size = frame_size
		self.update()

	def paintEvent(self, event):
		if not self.detections:
			return

		painter = QPainter(self)
		painter.setRenderHint(QPainter.Antialiasing)

		if self.frame_size.width() == 0 or self.frame_size.height() == 0:
			return

		# Always use the full widget extent for scaling
		scale_x = self.width() / (self.frame_size.width())
		scale_y = self.height() / (self.frame_size.height() + 100)

		# Define COCO skeleton connections (pairs of keypoint indices)
		skeleton = [
			(0, 1), (1, 3), (0, 2), (2, 4),  # Head
			(0, 5), (5, 7), (7, 9), (0, 6), (6, 8), (8, 10),  # Arms
			(5, 6), (5, 11), (6, 12), (11, 12),  # Torso
			(11, 13), (13, 15), (12, 14), (14, 16)  # Legs
		]

		# Keypoint index to name mapping (based on COCO/YOLO11 pose standard)
		keypoint_names = [
			"Nose",          # 0
			"Left Eye",      # 1
			"Right Eye",     # 2
			"Left Ear",      # 3
			"Right Ear",     # 4
			"Left Shoulder", # 5
			"Right Shoulder",# 6
			"Left Elbow",    # 7
			"Right Elbow",   # 8
			"Left Wrist",    # 9
			"Right Wrist",   # 10
			"Left Hip",      # 11
			"Right Hip",     # 12
			"Left Knee",     # 13
			"Right Knee",    # 14
			"Left Ankle",    # 15
			"Right Ankle"    # 16
		]

		for det in self.detections:
			color = QColor("#33FF99") if det["is_target"] else QColor("#33CCFF")

			# --- Segmentation mask mapping
			if self.show_polygon_masks and det["mask"] is not None and len(det["mask"]) > 0:
				try:
					points = []
					for point in det["mask"]:
						if len(point) >= 2:
							x = float(point[0]) * scale_x
							height = self.frame_size.height()
							y = (height - float(point[1])) * scale_y + 75
							points.append(QPointF(x, y))
					if len(points) > 2:
						polygon = QPolygonF(points)
						mask_color = QColor(color)
						mask_color.setAlpha(120)
						painter.setBrush(mask_color)
						painter.setPen(QPen(color, 1))
						painter.drawPolygon(polygon)
				except Exception:
					continue

			# Bounding box
			if self.show_box_masks:
				pen = QPen(color, 3)
				painter.setPen(pen)
				painter.setBrush(Qt.NoBrush)
				height = self.frame_size.height()
				flipped_y = (height - det["box"].y() - det["box"].height())
				scaled_rect = QRectF(
					det["box"].x() * scale_x,
					flipped_y * scale_y + 75,
					det["box"].width() * scale_x,
					det["box"].height() * scale_y
				)
				painter.drawRect(scaled_rect)

				# Draw label
				painter.setFont(QFont("Segoe UI", 12, QFont.Bold))
				label_text = f"{det['class_name']} {det['confidence']:.2f}"
				text_rect = painter.fontMetrics().boundingRect(label_text)
				label_pos = scaled_rect.topLeft() + QPointF(2, -8)
				if label_pos.y() - text_rect.height() < 0:
					label_pos = scaled_rect.topLeft() + QPointF(2, 20)
				background_rect = QRectF(label_pos.x() - 2, label_pos.y() - text_rect.height() - 2,
										text_rect.width() + 6, text_rect.height() + 4)
				painter.fillRect(background_rect, QColor(0, 0, 0, 200))
				painter.setPen(QPen(QColor(255, 255, 255)))
				painter.drawText(label_pos, label_text)

			# Draw keypoints and skeleton if available and enabled
			if self.show_keypoints and "keypoints" in det and det["keypoints"] is not None:
				keypoints = det["keypoints"]
				xy = keypoints.get("xy", [])
				confs = keypoints.get("conf", [1.0] * len(xy))  # Default to 1.0 if no conf
				if len(xy) == 0:
					continue

				# Safeguard: Flatten confs if it's nested
				if confs and isinstance(confs[0], list):
					confs = [item for sublist in confs for item in sublist]

				point_color = QColor(255, 0, 0)  # Red for keypoints
				line_color = QColor(255, 255, 0)  # Yellow for skeleton lines
				conf_threshold = 0.5  # Only draw if conf > this (adjust as needed)

				height = self.frame_size.height()
				scaled_points = []
				for j in range(len(xy)):
					if j >= len(confs) or confs[j] < conf_threshold:
						scaled_points.append(None)  # Skip low-conf points
						continue
					# Inside the keypoints loop in paintEvent
					point = xy[j]
					x = point[0][0] if isinstance(point[0], list) else point[0]  # Safeguard for nesting
					y = point[1][0] if isinstance(point[1], list) else point[1]
					scaled_x = float(x) * scale_x
					scaled_y = (height - float(y)) * scale_y + 75  # Intentional y-flip here, matching masks/boxes
					scaled_points.append(QPointF(scaled_x, scaled_y))


				# Draw keypoints as circles
				painter.setPen(QPen(point_color, 1))
				painter.setBrush(QBrush(point_color))
				for j, point in enumerate(scaled_points):
					if point:
						painter.drawEllipse(point, 3, 3)  # Small circle (radius 3)

						# Draw keypoint name label if enabled
						if self.show_keypoint_labels and j < len(keypoint_names):
							label_text = keypoint_names[j]
							painter.setFont(QFont("Segoe UI", 8, QFont.Normal))
							text_rect = painter.fontMetrics().boundingRect(label_text)
							label_pos = point + QPointF(5, -5)  # Offset from point
							background_rect = QRectF(label_pos.x() - 2, label_pos.y() - text_rect.height() - 2,
													text_rect.width() + 4, text_rect.height() + 4)
							painter.fillRect(background_rect, QColor(0, 0, 0, 150))
							painter.setPen(QPen(QColor(255, 255, 255)))
							painter.drawText(label_pos, label_text)

				# Draw skeleton lines between connected keypoints
				painter.setPen(QPen(line_color, 2))
				for start, end in skeleton:
					if start < len(scaled_points) and end < len(scaled_points):
						p1 = scaled_points[start]
						p2 = scaled_points[end]
						if p1 and p2:
							painter.drawLine(p1, p2)

# --- Main Application Window ---
class YOLOCommandCenter(QWidget):
	frame_to_process_signal = pyqtSignal(QImage)

	def __init__(self):
		super().__init__()
		self.model = None
		self.is_yoloe = False
		self.thread = None
		self.target_classes = []
		self.last_detections = []
		
		# Available YOLO models
		self.available_models = [
			"yolo11x.pt",
			"yolo11l.pt",
			"yolo11m.pt",
			"yolo11s.pt", 
			"yolo11n.pt",
			"yolo11x-seg.pt",
			"yolo11l-seg.pt",
			"yolo11m-seg.pt", 
			"yolo11s-seg.pt",
			"yolo11n-seg.pt",
			"yolo11n-pose.pt",
			"yoloe-11l-seg-pf.pt",
			"yoloe-11m-seg-pf.pt",
			"yoloe-11s-seg-pf.pt",
			"yoloe-11l-seg.pt",
			"yoloe-11m-seg.pt",
			"yoloe-11s-seg.pt",
			"yolo11n-pose.pt"
		]

		self.available_models.reverse()
		
		self.init_ui()
		self.init_camera()
		self.apply_stylesheet()
		self.update_workflow_state()

	def init_ui(self):
		self.setWindowTitle("YOLO Center - Try Demo!")
		self.setGeometry(100, 100, 1500, 950)
		main_layout = QHBoxLayout(self)
		main_layout.setContentsMargins(10, 10, 10, 10)
		main_layout.setSpacing(15)

		# Left Panel
		left_panel = QVBoxLayout()
		
		# Model loading with dropdown
		self.model_box = QGroupBox("STEP 1: Select & Load Model")
		model_layout = QVBoxLayout()
		
		# Model selection dropdown
		model_selection_layout = QHBoxLayout()
		model_selection_layout.addWidget(QLabel("Model:"))
		self.model_dropdown = QComboBox()
		self.model_dropdown.addItems(self.available_models)
		self.model_dropdown.setCurrentText(self.available_models[0])  # Default selection
		self.model_dropdown.currentTextChanged.connect(self.on_model_selected)
		model_selection_layout.addWidget(self.model_dropdown)
		
		# Custom model path option
		custom_layout = QHBoxLayout()
		custom_layout.addWidget(QLabel("Custom:"))
		self.model_path_box = QLineEdit()
		self.model_path_box.setPlaceholderText("Or enter custom model path...")
		self.browse_btn = QPushButton("Browse")
		self.browse_btn.clicked.connect(self.browse_model)
		custom_layout.addWidget(self.model_path_box)
		custom_layout.addWidget(self.browse_btn)
		
		# Load button
		self.load_model_btn = QPushButton("🔄 Load Selected Model")
		self.load_model_btn.clicked.connect(self.load_model)
		
		# Model info label
		self.model_info_label = QLabel("Select a model to load")
		self.model_info_label.setWordWrap(True)
		self.model_info_label.setStyleSheet("color: #888; font-style: italic;")
		
		model_layout.addLayout(model_selection_layout)
		model_layout.addLayout(custom_layout)
		model_layout.addWidget(self.load_model_btn)
		model_layout.addWidget(self.model_info_label)
		self.model_box.setLayout(model_layout)
		
		# Target classes - MORE IMPORTANT FOR YOLOE
		self.class_box = QGroupBox("STEP 2: Define Target Classes (REQUIRED for YOLOE)")
		class_layout = QVBoxLayout()
		
		# Add some default classes for YOLOE
		default_classes_layout = QHBoxLayout()
		self.add_person_btn = QPushButton("+ Person")
		self.add_person_btn.clicked.connect(lambda: self.add_class_directly("person"))
		self.add_car_btn = QPushButton("+ Bottle")
		self.add_car_btn.clicked.connect(lambda: self.add_class_directly("bottle"))
		self.add_phone_btn = QPushButton("+ Phone")
		self.add_phone_btn.clicked.connect(lambda: self.add_class_directly("phone"))
		default_classes_layout.addWidget(self.add_person_btn)
		default_classes_layout.addWidget(self.add_car_btn)
		default_classes_layout.addWidget(self.add_phone_btn)
		
		self.class_input = QLineEdit()
		self.class_input.setPlaceholderText("Enter class name (e.g., person, car, bottle)")
		self.class_input.returnPressed.connect(self.add_class)
		self.class_list = QListWidget()
		
		class_buttons_layout = QHBoxLayout()
		self.remove_class_btn = QPushButton("Remove Selected")
		self.remove_class_btn.clicked.connect(self.remove_class)
		self.clear_classes_btn = QPushButton("Clear All")
		self.clear_classes_btn.clicked.connect(self.clear_classes)
		self.configure_yoloe_btn = QPushButton("🔧 Configure YOLOE Embeddings")
		self.configure_yoloe_btn.clicked.connect(self.configure_yoloe)
		class_buttons_layout.addWidget(self.remove_class_btn)
		class_buttons_layout.addWidget(self.clear_classes_btn)
		
		class_layout.addWidget(QLabel("Quick Add:"))
		class_layout.addLayout(default_classes_layout)
		class_layout.addWidget(QLabel("Manual Entry:"))
		class_layout.addWidget(self.class_input)
		class_layout.addWidget(self.class_list)
		class_layout.addLayout(class_buttons_layout)
		class_layout.addWidget(self.configure_yoloe_btn)
		self.class_box.setLayout(class_layout)
		
		# Detection controls
		self.control_box = QGroupBox("STEP 3: Configure & Run Detection")
		control_layout = QVBoxLayout()

		self.show_box_chk = QCheckBox("Show Box Overlay")
		self.show_box_chk.setChecked(True)
		self.show_box_chk.stateChanged.connect(lambda s: self.overlay.set_box_polygon(s == Qt.Checked))
		
		self.show_mask_chk = QCheckBox("Show Mask Overlay")
		self.show_mask_chk.setChecked(True)
		self.show_mask_chk.stateChanged.connect(lambda s: self.overlay.set_show_polygon(s == Qt.Checked))
		
		# Confidence threshold
		self.conf_slider = QSlider(Qt.Horizontal)
		self.conf_slider.setRange(5, 95)  # Lower minimum for better detection
		self.conf_slider.setValue(35)  # Lower default for YOLOv11
		self.conf_label = QLabel(f"Confidence Threshold: {self.conf_slider.value() / 100:.2f}")
		self.conf_slider.valueChanged.connect(lambda v: self.conf_label.setText(f"Confidence Threshold: {v / 100:.2f}"))
		
		# Options
		self.show_all_chk = QCheckBox("Show all detected classes")
		self.show_all_chk.setChecked(False)
		
		# Detection info
		self.detection_info = QLabel("For YOLOE: Define target classes and configure embeddings first!")
		self.detection_info.setStyleSheet("color: #FF6B6B; font-style: italic; font-weight: bold;")
		self.detection_info.setWordWrap(True)

		control_layout.addWidget(self.show_box_chk)
		control_layout.addWidget(self.show_mask_chk)
		control_layout.addWidget(self.conf_label)
		control_layout.addWidget(self.conf_slider)
		control_layout.addWidget(self.show_all_chk)
		control_layout.addWidget(self.detection_info)
		self.control_box.setLayout(control_layout)
		
		left_panel.addWidget(self.model_box)
		left_panel.addWidget(self.class_box)
		left_panel.addWidget(self.control_box)
		left_panel.addStretch()

		# Center Panel
		center_panel = QVBoxLayout()
		video_container = QWidget()
		video_layout = QVBoxLayout(video_container)
		video_layout.setContentsMargins(0, 0, 0, 0)
		
		self.viewfinder = QCameraViewfinder()
		self.overlay = Overlay(self.viewfinder)
		video_layout.addWidget(self.viewfinder)
		
		action_layout = QHBoxLayout()
		self.run_btn = QPushButton("🚀 Start Detection")
		self.run_btn.clicked.connect(self.run_detection)
		self.pause_btn = QPushButton("⏸️ Pause")
		self.pause_btn.clicked.connect(self.toggle_pause)
		self.stop_btn = QPushButton("⏹️ Stop")
		self.stop_btn.clicked.connect(self.stop_detection)
		action_layout.addWidget(self.run_btn)
		action_layout.addWidget(self.pause_btn)
		action_layout.addWidget(self.stop_btn)
		
		center_panel.addWidget(video_container, 1)
		center_panel.addLayout(action_layout)

		# Right Panel
		right_panel = QVBoxLayout()
		
		# Stats
		stats_box = QGroupBox("Real-time Stats")
		stats_layout = QVBoxLayout()
		self.fps_label = self.create_stat_label("FPS", "--")
		self.det_count_label = self.create_stat_label("Detections", "0")
		self.model_status_label = self.create_stat_label("Model", "Not Loaded")
		stats_layout.addWidget(self.fps_label)
		stats_layout.addWidget(self.det_count_label)
		stats_layout.addWidget(self.model_status_label)
		stats_box.setLayout(stats_layout)
		
		# Log and export
		log_box = QGroupBox("Event Log & Export")
		log_layout = QVBoxLayout()
		self.event_log = QTextEdit()
		self.event_log.setReadOnly(True)
		self.export_json_btn = QPushButton("📄 Export Detections (JSON)")
		self.export_json_btn.clicked.connect(self.export_detections)
		log_layout.addWidget(self.event_log)
		log_layout.addWidget(self.export_json_btn)
		log_box.setLayout(log_layout)
		
		right_panel.addWidget(stats_box)
		right_panel.addWidget(log_box, 1)

		main_layout.addLayout(left_panel, 1)
		main_layout.addLayout(center_panel, 2)
		main_layout.addLayout(right_panel, 1)

	def create_stat_label(self, name, value):
		label = QLabel(f"<h4>{name}</h4><p style='font-size: 18pt; margin: 0;'>{value}</p>")
		label.setAlignment(Qt.AlignCenter)
		label.setObjectName("statLabel")
		return label

	def on_model_selected(self, model_name):
		self.model_path_box.clear()
		# Update model info
		if "yoloe" in model_name.lower() and "pf.pt" not in model_name.lower():
			self.model_info_label.setText(f"Selected: {model_name} (YOLOE - Open Vocabulary)")
			self.detection_info.setText("YOLOE Selected: Define target classes and configure embeddings!")
			self.detection_info.setStyleSheet("color: #FF6B6B; font-style: italic; font-weight: bold;")
		elif "seg" in model_name.lower():
			self.model_info_label.setText(f"Selected: {model_name} (Segmentation model)")
			self.detection_info.setText("Standard YOLO: Works with any objects")
			self.detection_info.setStyleSheet("color: #888; font-style: italic;")
		else:
			self.model_info_label.setText(f"Selected: {model_name} (Detection model)")
			self.detection_info.setText("Standard YOLO: Works with any objects")
			self.detection_info.setStyleSheet("color: #888; font-style: italic;")

	def browse_model(self):
		file_path, _ = QFileDialog.getOpenFileName(
			self, "Select YOLO Model", "", 
			"YOLO Models (*.pt);;All Files (*)"
		)
		if file_path:
			self.model_path_box.setText(file_path)
			self.model_dropdown.setCurrentIndex(-1)  # Clear dropdown selection

	def init_camera(self):
		try:
			available_cameras = QCameraInfo.availableCameras()
			if not available_cameras:
				self.log("❌ CRITICAL: No cameras found.")
				return
			
			self.camera = QCamera(available_cameras[0])
			self.camera.setViewfinder(self.viewfinder)
			
			self.probe = QVideoProbe()
			if self.probe.setSource(self.camera):
				self.probe.videoFrameProbed.connect(self.frame_probed)
			else:
				self.log("❌ CRITICAL: Could not connect video probe.")
			
			self.camera.start()
			self.log("✅ Camera initialized.")
		except Exception as e:
			self.log(f"❌ Camera initialization error: {e}")
		
	def frame_probed(self, frame):
		if self.thread and self.thread.isRunning():
			self.frame_to_process_signal.emit(frame.image())

	def get_selected_model_path(self):
		"""Get the currently selected model path"""
		custom_path = self.model_path_box.text().strip()
		if custom_path:
			return custom_path
		else:
			return self.model_dropdown.currentText()

	def load_model(self):
		model_path = self.get_selected_model_path()
		
		if not model_path:
			self.log("❌ Please select or enter a model path.")
			return
		
		self.log(f"📥 Loading model: {model_path}...")
		QApplication.processEvents()
		
		try:
			# Load the model using our custom function
			self.model, self.is_yoloe = load_yolo_model(model_path, self.target_classes)
			
			# Check if it's a segmentation model
			is_seg_model = "seg" in model_path.lower()
			model_type = "YOLOE" if self.is_yoloe else ("Segmentation" if is_seg_model else "Detection")
			
			self.log(f"✅ {model_type} model loaded successfully!")
			self.model_status_label.setText(f"<h4>Model</h4><p style='font-size: 14pt; margin: 0;'>{os.path.basename(model_path)}</p>")
			
			# Show appropriate tips based on model type
			if self.is_yoloe:
				self.log("🔧 YOLOE model loaded! You need to:")
				self.log("   1. Add target classes (use quick buttons or manual entry)")
				self.log("   2. Click 'Configure YOLOE Embeddings'")
				self.log("   3. Then start detection")
				self.configure_yoloe_btn.setEnabled(True)
			else:
				if is_seg_model:
					self.log("💡 Tip: Segmentation masks will be displayed over detected objects.")
				else:
					self.log("💡 Tip: Only bounding boxes will be displayed (no segmentation).")
				self.log("💡 Standard YOLO: Ready to detect without additional configuration.")
				self.configure_yoloe_btn.setEnabled(False)
				
		except Exception as e:
			self.log(f"❌ Model loading error: {e}")
			QMessageBox.critical(self, "Model Load Error", 
							   f"Failed to load model: {model_path}\n\nError: {str(e)}\n\n"
							   f"Make sure the model file exists and is a valid YOLO model.")
			return
		
		self.update_workflow_state()

	def add_class_directly(self, class_name):
		"""Add a class directly without using the input field"""
		if class_name and class_name not in self.target_classes:
			self.target_classes.append(class_name)
			self.class_list.addItem(class_name)
			self.log(f"➕ Added '{class_name}' to target classes.")
		self.update_workflow_state()

	def add_class(self):
		class_name = self.class_input.text().strip().lower()
		if class_name and class_name not in self.target_classes:
			self.target_classes.append(class_name)
			self.class_list.addItem(class_name)
			self.class_input.clear()
			self.log(f"➕ Added '{class_name}' to target classes.")
		self.update_workflow_state()

	def remove_class(self):
		for item in self.class_list.selectedItems():
			self.target_classes.remove(item.text())
			self.class_list.takeItem(self.class_list.row(item))
			self.log(f"➖ Removed '{item.text()}' from target classes.")
		self.update_workflow_state()

	def clear_classes(self):
		self.target_classes.clear()
		self.class_list.clear()
		self.log("🗑️ Cleared all target classes.")
		self.update_workflow_state()

	def configure_yoloe(self):
		"""Configure YOLOE model with text embeddings"""
		if not self.model or not self.is_yoloe:
			self.log("❌ This is only for YOLOE models.")
			return
		
		if not self.target_classes:
			self.log("❌ Please add some target classes first.")
			return
		
		self.log("🔧 Configuring YOLOE embeddings...")
		QApplication.processEvents()
		
		try:
			if self.stop_btn.isEnabled():
				self.stop_detection()
				self.load_model()
			# Generate text embeddings for the target classes
			embeddings = self.model.get_text_pe(self.target_classes)
			# Set the classes with their embeddings
			self.model.set_classes(self.target_classes, embeddings)
			self.log(f"✅ YOLOE configured for: {', '.join(self.target_classes)}")
			self.log("🚀 Ready for detection!")
		except Exception as e:
			self.log(f"❌ Embeddings configuration failed: {e}")
			QMessageBox.critical(self, "YOLOE Configuration Error", 
							   f"Failed to configure YOLOE embeddings.\nError: {e}")
		
		self.update_workflow_state()
		time.sleep(0.4)
		self.run_detection()

	def run_detection(self):
		if not self.model:
			self.log("❌ Please load a model first.")
			return
		
		# Check YOLOE requirements
		if self.is_yoloe and not self.target_classes:
			self.log("❌ YOLOE requires target classes. Please add some classes first.")
			QMessageBox.warning(self, "YOLOE Requirements", 
							  "YOLOE models require target classes to be defined.\n"
							  "Please add some classes and configure embeddings first.")
			return
			
		self.log("🚀 Starting detection...")
		self.thread = DetectionThread(self.model, self.is_yoloe, self.target_classes, self.conf_slider, self.show_all_chk)
		self.frame_to_process_signal.connect(self.thread.process_frame)
		self.thread.detections_ready.connect(self.handle_detections)
		self.thread.stats_update.connect(self.update_stats)
		self.thread.log_message.connect(self.log)
		self.thread.start()
		
		self.update_workflow_state()

	def handle_detections(self, detections, frame_size):
		self.last_detections = detections
		self.overlay.set_detections(detections, frame_size)

	def stop_detection(self):
		if self.thread:
			self.log("🛑 Stopping detection...")
			try:
				self.frame_to_process_signal.disconnect(self.thread.process_frame)
			except:
				pass
			self.thread.stop()
			self.thread = None
			self.overlay.set_detections([], self.viewfinder.size())
			self.update_stats(0, 0)
		self.update_workflow_state()

	def toggle_pause(self):
		if self.thread and self.thread.isRunning():
			self.thread.toggle_pause()
		
	def resizeEvent(self, event):
		if hasattr(self, 'overlay') and hasattr(self, 'viewfinder'):
			self.overlay.resize(self.viewfinder.size())
		super().resizeEvent(event)

	def update_workflow_state(self):
		model_loaded = self.model is not None
		is_running = self.thread is not None and self.thread.isRunning()
		
		self.class_box.setEnabled(model_loaded)
		self.control_box.setEnabled(model_loaded)
		
		# YOLOE specific button
		self.configure_yoloe_btn.setEnabled(model_loaded and self.is_yoloe and len(self.target_classes) > 0)
		
		self.run_btn.setEnabled(model_loaded and not is_running)
		self.pause_btn.setEnabled(is_running)
		self.stop_btn.setEnabled(is_running)
		self.export_json_btn.setEnabled(bool(self.last_detections) and not is_running)
		
		# Update load button text based on state
		if is_running:
			self.load_model_btn.setEnabled(False)
		else:
			self.load_model_btn.setEnabled(True)

	def log(self, message):
		timestamp = datetime.now().strftime("%H:%M:%S")
		self.event_log.append(f"<b>[{timestamp}]</b> {message}")
		self.event_log.verticalScrollBar().setValue(self.event_log.verticalScrollBar().maximum())

	def update_stats(self, fps, det_count):
		self.fps_label.setText(f"<h4>FPS</h4><p style='font-size: 18pt; margin: 0;'>{fps:.1f}</p>")
		self.det_count_label.setText(f"<h4>Detections</h4><p style='font-size: 18pt; margin: 0;'>{det_count}</p>")

	def export_detections(self):
		if not self.last_detections:
			self.log("❌ No detections to export.")
			return
		
		export_data = {
			'timestamp': datetime.now().isoformat(),
			'model': self.get_selected_model_path(),
			'is_yoloe': self.is_yoloe,
			'target_classes': self.target_classes,
			'confidence_threshold': self.conf_slider.value() / 100.0,
			'detections': []
		}
		
		for d in self.last_detections:
			mask_data = None
			if d['mask'] is not None:
				try:
					mask_data = d['mask'].tolist() if hasattr(d['mask'], 'tolist') else list(d['mask'])
				except:
					mask_data = None
			
			export_data['detections'].append({
				'class_name': d['class_name'],
				'confidence': d['confidence'],
				'box': [d['box'].x(), d['box'].y(), d['box'].width(), d['box'].height()],
				'mask': mask_data,
				'is_target': d['is_target']
			})
			
		try:
			path, _ = QFileDialog.getSaveFileName(
				self, "Save Detections", 
				f"detections_{datetime.now():%Y%m%d_%H%M%S}.json", 
				"JSON Files (*.json)"
			)
			if path:
				with open(path, 'w') as f:
					json.dump(export_data, f, indent=4)
				self.log(f"✅ Detections exported to {os.path.basename(path)}")
		except Exception as e:
			self.log(f"❌ Export error: {e}")
			
	def closeEvent(self, event):
		try:
			if hasattr(self, 'camera'):
				self.camera.stop()
			self.stop_detection()
		except:
			pass
		event.accept()

	def apply_stylesheet(self):
		self.setStyleSheet("""
			QWidget { 
				font-family: 'Segoe UI', Arial, sans-serif; 
				font-size: 11pt; 
				color: #e0e0e0; 
			}
			YOLOCommandCenter { 
				background-color: #1e1e1e; 
			}
			QGroupBox { 
				background-color: #2d2d2d; 
				border: 1px solid #444; 
				border-radius: 8px; 
				margin-top: 10px; 
				font-weight: bold; 
				font-size: 12pt; 
				padding-top: 15px;
			}
			QGroupBox::title { 
				subcontrol-origin: margin; 
				subcontrol-position: top center; 
				padding: 5px 10px; 
				background-color: #007acc; 
				border-radius: 5px; 
				color: white; 
			}
			QCameraViewfinder { 
				border: 2px solid #444; 
				border-radius: 8px; 
				background-color: black; 
			}
			QLabel#statLabel { 
				background-color: #252526; 
				border: 1px solid #444; 
				border-radius: 8px; 
				padding: 10px; 
			}
			QLineEdit, QTextEdit, QListWidget { 
				background-color: #252526; 
				border: 1px solid #444; 
				border-radius: 5px; 
				padding: 8px; 
			}
			QComboBox {
				background-color: #252526;
				border: 1px solid #444;
				border-radius: 5px;
				padding: 8px;
				min-width: 150px;
			}
			QComboBox::drop-down {
				border: none;
				background-color: #007acc;
				border-radius: 3px;
				width: 20px;
			}
			QComboBox::down-arrow {
				image: none;
				border: 2px solid white;
				border-top: none;
				border-left: none;
				width: 6px;
				height: 6px;
				margin-right: 6px;
			}
			QComboBox QAbstractItemView {
				background-color: #252526;
				border: 1px solid #444;
				border-radius: 5px;
				selection-background-color: #007acc;
			}
			QPushButton { 
				background-color: #007acc; 
				color: white; 
				border: none; 
				border-radius: 5px; 
				padding: 10px; 
				font-weight: bold; 
			}
			QPushButton:hover { 
				background-color: #0099ff; 
			}
			QPushButton:disabled { 
				background-color: #444; 
				color: #888; 
			}
			QSlider::groove:horizontal {
				border: 1px solid #444;
				height: 8px;
				background: #252526;
				margin: 2px 0;
				border-radius: 4px;
			}
			QSlider::handle:horizontal {
				background: #007acc;
				border: 1px solid #444;
				width: 18px;
				margin: -2px 0;
				border-radius: 9px;
			}
			QSlider::handle:horizontal:hover {
				background: #0099ff;
			}
		""")

if __name__ == "__main__":
	app = QApplication(sys.argv)
	app.setApplicationName("YOLO Detection Center")
	
	center = YOLOCommandCenter()
	center.showMaximized()   # This will make it fill the screen but remain windowed
	
	sys.exit(app.exec_())
