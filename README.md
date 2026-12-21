# 帝王蟹視覺辨識 · King Crab Vision Classifier

以 YOLO11n-cls 判斷帝王蟹／非帝王蟹，並以 YOLO11n-pose 標示 10 個 coxa 關鍵點（Pose: coxa N/5 pairs）。

- 資料集：114 張（train 100 / val 14，驗證集全真實影像：4 帝王蟹＋10 非帝王蟹）
- 模型：`best_cls.pt`、`best_pose.pt`
- 只接受蟹腹面相片；未經真蟹實船驗證，只作示範及研究用途。

本 repo 用於 Render 免費 Python Web Service 部署：
- Build Command: `pip install -r requirements.txt`
- Start Command: `python app.py`
