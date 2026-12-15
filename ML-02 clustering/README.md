# EEG Signal Clustering Pipeline (`ML-02 clustering`)

โปรเจกต์จัดกลุ่มสัญญาณ EEG แบบ Unsupervised ด้วย K-Means Clustering โดยปรับโค้ดจากชุดข้อมูล Bonn มาใช้กับข้อมูล 32 ช่องสัญญาณ (`Fp1`–`O2`, 8,064 แถว) ของเรา

## โครงสร้างไฟล์และสคริปต์

* `step1.py`: โหลดข้อมูลจากไฟล์ CSV ลบคอลัมน์ว่างที่ขึ้นต้นด้วย `Unnamed` เพิ่มคอลัมน์ `sample_index` และบันทึกเป็น `results/eeg_raw.csv`
* `step2.py`: กรองสัญญาณความถี่สูงด้วย Butterworth Low-pass filter และสกัดฟีเจอร์รายช่องสัญญาณทั้ง Time domain (`std`, `min`, `max`, `range`, `skewness`, `kurtosis`, `line_length`, `zero_cross`) และ Frequency domain (`log` และ `relative` band power ของ `delta`, `theta`, `alpha`, `beta`, `gamma`) บันทึกเป็น `results/eeg_features.csv`
* `step3.py`: ทำ Standardization (`StandardScaler`) ทดสอบ Elbow method + Silhouette score (`k = 2..10`) เทรน K-Means (`k = 5` และ `k = 2`) และลดมิติด้วย PCA 2 มิติ บันทึก `results/elbow_result.csv`, `results/cluster_result.csv` และ `results/cluster_centers.csv`
* `step4.py`: ประเมินคุณภาพการจัดกลุ่มด้วย Internal metrics (`silhouette`, `davies_bouldin`, `calinski_harabasz`) และรองรับ External metrics (`ARI`, `NMI`, `purity`) หากมีคอลัมน์เฉลย บันทึกเป็น `results/evaluation.csv`
* `step5.py`: อ่านไฟล์ผลลัพธ์ใน `results/*.csv` และสร้างกราฟลงโฟลเดอร์ `figures/*.png`
* `step6.py`: ปรับจูนพารามิเตอร์ K-Means (`k`, `init`, `n_init`, `max_iter`, `algorithm`, `scaler`) ทดสอบความเสถียรข้าม 10 random seeds และบันทึกผลลง `results/`
* `.gitignore`: ละเว้นไฟล์ชั่วคราว/แคชของ Python และ environment

## วิธีรันโค้ด

รันเรียงตามลำดับในโฟลเดอร์โปรเจกต์:

```bash
python step1.py
python step2.py
python step3.py
python step4.py
python step6.py
python step5.py
