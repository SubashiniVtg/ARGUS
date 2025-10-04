ARGUS - Multi-Modal Fake Detection Web App
Features:
- Detects fake/real images, videos, and audio files.
- rPPG-based physiological check for videos.
- pHash matching against known-fakes database.
- Cross-modal consensus score and forensic registry (SHA256 stamps).
- Simple Flask web UI.

for first time running 
Step 1: Open a Terminal in the Project Folder

Place the whole project folder argus_complete somewhere (e.g., C:\Users\YourName\argus_complete).

Open Command Prompt (or PowerShell).

Navigate into the project:

cd C:\Users\YourName\argus_complete

🟦 Step 2: Create a Virtual Environment (recommended)

This keeps dependencies clean.

python -m venv venv


Activate it:

venv\Scripts\activate

🟦 Step 3: Install Dependencies

Run:

pip install --upgrade pip
pip install -r requirements.txt


⚠️ If torch or torchvision fails (sometimes on Windows pip), install them from PyTorch’s official wheel:

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu


(If you have GPU, change cpu to cu121 etc.)

🟦 Step 4: Run the Flask App

Now start the server:

python app.py


If everything is good, you’ll see:

 * Running on http://127.0.0.1:5000/ (Press CTRL+C to quit)

🟦 Step 5: Use the Web App

Open your browser at http://127.0.0.1:5000
.

Upload an image, video, or audio file.

You’ll get back results:

Score (0 = Fake, 1 = Real)

Plots (rPPG graph, spectrogram, sample frame)

pHash matches if any fake image is in DB

Consensus score if multiple files uploaded.

🟦 Step 6: (Optional) Add Known Fake Images DB

If you want pHash matching:

Put known fake images into dataset/known_fakes/.

Run:

python src/dataset_prep.py


→ builds outputs/phash_db.json.

Now when you upload an image, it checks against your fake DB.

Run:
python app.py
# ARGUS
