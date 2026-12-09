---
title: Chile Bird ID
emoji: 🐦
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: mit
---

# Chile Bird ID

Upload a photo of a bird seen in Chile and get the species, its Chilean name, conservation status,
a short fact and its song. In Spanish or English.

Sube una foto de un ave vista en Chile y obtén la especie, su nombre en Chile, su estado de
conservación, un dato y su canto. En español o inglés.

A COCO-pretrained Faster R-CNN finds the bird and crops to it (a fast MobileNet-v3 one first, a ResNet-50 one when it is unsure); BioCLIP (ViT-B/16), fine-tuned end to end
on Creative Commons photos from iNaturalist, names one of 75 common Chilean species. An optional
region + month prior breaks ties. Test set: 90.7% top-1 (91.7% with region and month), 96.3% top-5;
probabilities are temperature-calibrated, and a "Not sure" warning appears below 40%.

Code, training and evaluation: https://github.com/Piposaurio24/Bird-Recon
