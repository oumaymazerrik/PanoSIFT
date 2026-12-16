# PanoSIFT

Application Streamlit pour assembler deux photos qui se chevauchent. Le traitement détecte les points SIFT, estime une homographie avec RANSAC, puis fusionne les images en pondérant les pixels selon leur distance aux bords.

## Lancement sous PowerShell

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Charge deux photos de la même scène, clique sur **Créer le panorama**, puis télécharge le PNG. Chaque photo est redimensionnée à 1 600 pixels maximum sur son côté le plus long.
