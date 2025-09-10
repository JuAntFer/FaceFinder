import sys
import os
import cv2
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QProgressBar, QListWidget, QMessageBox, QListWidgetItem,
    QLineEdit, QFrame, QScrollArea, QGridLayout, QComboBox
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QIcon, QPixmap, QImage, QPainter, QPen

from .processor import process_images
from .face_recognition import get_face_embeddings


class Worker(QThread):
    progress = pyqtSignal(int)
    finished = pyqtSignal(list)

    def __init__(self, data_dir, ref_embeddings, output_dir, mode):
        super().__init__()
        self.data_dir = data_dir
        self.ref_embeddings = ref_embeddings
        self.output_dir = output_dir
        self.mode = mode

    def run(self):
        results = process_images(
            self.data_dir,
            self.ref_embeddings,
            self.output_dir,
            mode=self.mode,
            progress_callback=self.progress.emit
        )
        self.finished.emit(results)


class FaceThumbnail(QLabel):
    """Miniature cliquable pour un visage détecté"""
    def __init__(self, pixmap, embedding, parent=None):
        super().__init__(parent)
        self.setPixmap(pixmap.scaled(100, 100, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.setFixedSize(110, 110)
        self.setAlignment(Qt.AlignCenter)
        self.embedding = embedding
        self.selected = False
        self.setStyleSheet("border: 2px solid transparent; border-radius: 6px;")

    def mousePressEvent(self, event):
        self.selected = not self.selected
        if self.selected:
            self.setStyleSheet("border: 3px solid #2E86C1; border-radius: 6px;")
        else:
            self.setStyleSheet("border: 2px solid transparent; border-radius: 6px;")


class FaceFinderGUI(QWidget):
    def __init__(self):
        super().__init__()
        self.data_dir = ""
        self.ref_img = ""
        self.ref_faces = []  # (pixmap, embedding)
        self.output_dir = "./output"
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()
        layout.setSpacing(15)

        # --- Header ---
        header = QLabel("🔎 Face Finder.AI")
        header.setAlignment(Qt.AlignCenter)
        header.setStyleSheet("font-size: 26px; font-weight: 600; color: #2E86C1; margin: 10px;")

        # --- Input fields ---
        self.input_data = QLineEdit()
        self.input_data.setPlaceholderText("No dataset folder selected")
        self.input_data.setReadOnly(True)
        btn_browse_data = QPushButton("Browse")

        self.input_ref = QLineEdit()
        self.input_ref.setPlaceholderText("No reference image selected")
        self.input_ref.setReadOnly(True)
        btn_browse_ref = QPushButton("Browse")

        self.input_output = QLineEdit(self.output_dir)
        self.input_output.setReadOnly(True)
        btn_browse_output = QPushButton("Browse")

        def make_row(label, widget, button):
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            row.addWidget(widget, stretch=1)
            row.addWidget(button)
            return row

        # --- Mode selection ---
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mode:"))
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["Individually", "Together"])
        mode_row.addWidget(self.combo_mode)

        # --- Face thumbnails area ---
        faces_label = QLabel("Select faces from reference image:")
        self.faces_area = QScrollArea()
        self.faces_area.setWidgetResizable(True)
        self.faces_container = QWidget()
        self.faces_layout = QGridLayout()
        self.faces_container.setLayout(self.faces_layout)
        self.faces_area.setWidget(self.faces_container)

        # --- Progress bar ---
        self.progress = QProgressBar()
        self.progress.setAlignment(Qt.AlignCenter)
        self.progress.setFormat("%p%")

        # --- Results panel ---
        results_label = QLabel("Results")
        results_label.setStyleSheet("font-size: 16px; font-weight: bold; margin-top: 10px;")
        self.results_list = QListWidget()
        self.results_list.setFrameShape(QFrame.StyledPanel)

        # --- Buttons ---
        btn_start = QPushButton("🚀 Start Processing")
        btn_start.setObjectName("btnPrimary")

        btn_open_output = QPushButton("📂 Open Output Folder")
        btn_open_output.setObjectName("btnSecondary")
        btn_open_output.setEnabled(False)

        # Connections
        btn_browse_data.clicked.connect(self.select_data_dir)
        btn_browse_ref.clicked.connect(self.select_ref_img)
        btn_browse_output.clicked.connect(self.select_output_dir)
        btn_start.clicked.connect(self.start_processing)
        btn_open_output.clicked.connect(self.open_output_folder)
        self.btn_open_output = btn_open_output

        # Layout stacking
        layout.addWidget(header)
        layout.addLayout(make_row("Dataset:", self.input_data, btn_browse_data))
        layout.addLayout(make_row("Reference:", self.input_ref, btn_browse_ref))
        layout.addLayout(make_row("Output:", self.input_output, btn_browse_output))
        layout.addLayout(mode_row)
        layout.addWidget(faces_label)
        layout.addWidget(self.faces_area, stretch=1)
        layout.addWidget(btn_start)
        layout.addWidget(self.progress)
        layout.addWidget(results_label)
        layout.addWidget(self.results_list)
        layout.addWidget(btn_open_output)

        # --- Window setup ---
        self.setLayout(layout)
        self.setWindowTitle("Face Finder - Smart HMI")
        self.setWindowIcon(QIcon.fromTheme("face-recognition"))
        self.resize(750, 600)

        # --- Modern style ---
        self.setStyleSheet("""
            QWidget {
                font-family: 'Segoe UI', Arial;
                font-size: 13px;
                background: #f4f6f7;
            }
            QLineEdit {
                background: white;
                padding: 6px 8px;
                border-radius: 6px;
                border: 1px solid #ccc;
            }
            QLabel {
                color: #2c3e50;
            }
            QPushButton {
                padding: 6px 12px;
                border-radius: 6px;
                background: #ecf0f1;
                color: #2c3e50;
            }
            QPushButton:hover {
                background: #d0d7de;
            }
            QPushButton#btnPrimary {
                background: #2E86C1;
                color: white;
                font-size: 15px;
                font-weight: bold;
                padding: 8px 16px;
            }
            QPushButton#btnPrimary:hover {
                background: #1F618D;
            }
            QPushButton#btnSecondary {
                background: #27ae60;
                color: white;
                padding: 6px 12px;
                font-weight: bold;
            }
            QPushButton#btnSecondary:hover {
                background: #1e8449;
            }
            QProgressBar {
                border: 1px solid #bbb;
                border-radius: 6px;
                background: #ecf0f1;
                height: 20px;
                text-align: center;
            }
            QProgressBar::chunk {
                background: #2E86C1;
                border-radius: 6px;
            }
            QListWidget {
                background: white;
                border: 1px solid #ddd;
                border-radius: 6px;
            }
        """)

    def select_data_dir(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Dataset Folder")
        if folder:
            self.data_dir = folder
            self.input_data.setText(folder)

    def select_ref_img(self):
        file, _ = QFileDialog.getOpenFileName(
            self, "Select Reference Image", "",
            "Images (*.jpg *.png *.jpeg)"
        )
        if file:
            self.ref_img = file
            self.input_ref.setText(file)
            self.load_faces_from_ref()

    def load_faces_from_ref(self):
        """Détecte et affiche les visages de l'image de référence"""
        self.ref_faces.clear()
        for i in reversed(range(self.faces_layout.count())):
            self.faces_layout.itemAt(i).widget().deleteLater()

        img = cv2.imread(self.ref_img)
        embeddings = get_face_embeddings(img)

        if not embeddings:
            QMessageBox.warning(self, "No Faces", "No faces detected in the reference image.")
            return

        for idx, (emb, (x1,y1,x2,y2)) in enumerate(embeddings):
            face_crop = img[y1:y2, x1:x2]
            rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch*w, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qimg)
            thumb = FaceThumbnail(pixmap, emb)
            self.faces_layout.addWidget(thumb, idx//5, idx%5)
            self.ref_faces.append(thumb)

    def select_output_dir(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if folder:
            self.output_dir = folder
            self.input_output.setText(folder)

    def start_processing(self):
        if not self.data_dir or not self.ref_img:
            QMessageBox.warning(self, "⚠️ Missing Input", "Please select dataset folder and reference image.")
            return

        selected_embeddings = [thumb.embedding for thumb in self.ref_faces if thumb.selected]
        if not selected_embeddings:
            QMessageBox.warning(self, "⚠️ No Face Selected", "Please select at least one face from the reference image.")
            return

        self.progress.setValue(0)
        self.results_list.clear()
        self.btn_open_output.setEnabled(False)

        mode = self.combo_mode.currentText().lower()
        self.worker = Worker(self.data_dir, selected_embeddings, self.output_dir, mode)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.finished.connect(self.show_results)
        self.worker.start()

    def show_results(self, results):
        if not results:
            QMessageBox.warning(self, "No Results", "No matching faces found.")
        else:
            for r in results:
                item = QListWidgetItem(os.path.basename(r))
                pixmap = QPixmap(r).scaled(60, 60, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                item.setIcon(QIcon(pixmap))
                item.setToolTip(r)
                self.results_list.addItem(item)

            QMessageBox.information(
                self, "✅ Done",
                f"Saved {len(results)} images in:\n{self.output_dir}"
            )
            self.btn_open_output.setEnabled(True)

    def open_output_folder(self):
        os.startfile(self.output_dir)  # Windows only (adapt Linux/Mac)


def run_gui():
    app = QApplication(sys.argv)
    gui = FaceFinderGUI()
    gui.show()
    sys.exit(app.exec_())

