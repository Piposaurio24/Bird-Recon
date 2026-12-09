---
title: Chile Bird ID
emoji: 🐦
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Name 75 Chilean birds from a photo, on your device
custom_headers:
  cross-origin-embedder-policy: credentialless
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# Chile Bird ID

Upload a photo of a bird seen in Chile and get the species, its Chilean name, conservation status,
a short fact and its song. In Spanish or English.

Sube una foto de un ave vista en Chile y obtén la especie, su nombre en Chile, su estado de
conservación, un dato y su canto. En español o inglés.

**Everything runs in your browser** (onnxruntime-web): the photo never leaves your device. The models
download once (about 110 MB, plus 44 MB the first time a photo needs the second detector) and are then
kept by the browser.

A fast MobileNet-v3 Faster R-CNN finds the bird (a ResNet-50 one when it is unsure) and crops to it;
BioCLIP (ViT-B/16), fine-tuned end to end on Creative Commons photos from iNaturalist, names one of 75
common Chilean species. An optional region + month prior breaks ties. Test set: 90.7% top-1 (91.7% with
region and month), 96.3% top-5; probabilities are temperature-calibrated, and a "Not sure" warning
appears below 40%. The weights are stored as 8-bit numbers to make the download smaller.

Code, training and evaluation: https://github.com/Piposaurio24/Bird-Recon
