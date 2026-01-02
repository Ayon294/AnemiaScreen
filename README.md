\# AnemiaScreen: Multi-Modal Attention-Based Anemia Screening (AneRBC-I)



\## Overview

This repository contains the full implementation of \*\*AnemiaScreen\*\*, a multi-modal deep learning system for automated anemia screening using:



\- \*\*RBC images\*\* (microscopy)

\- \*\*CBC numeric features\*\*

\- \*\*Morphology text reports\*\*



The proposed model uses an \*\*attention-based fusion\*\* mechanism to adaptively combine visual and clinical information for binary classification:

\- `1` = Anemic

\- `0` = Healthy



---



\## Dataset

\- \*\*Dataset:\*\* AneRBC-I  

\- \*\*DOI:\*\* https://doi.org/10.1093/database/baae120  

\- Images and reports are not included in this repository due to dataset licensing/size.



---



\## Methodology (Implemented)

\### Proposed Model: Attention Fusion (AnemiaScreen)

1\. \*\*Image Encoder:\*\* ResNet50 (ImageNet pretrained)

2\. \*\*Text Encoder:\*\* BERT (`bert-base-uncased`) using morphology report text

3\. \*\*CBC Encoder:\*\* MLP using 9 CBC fields  

&nbsp;  `WBC, RBC, Hemoglobin, HCT, MCV, MCH, MCHC, RDW, Platelets`

4\. \*\*Attention-based Fusion:\*\* learns a scalar weight α to combine image vs clinical embeddings

5\. \*\*Classifier:\*\* fully-connected layers → 2 classes



---



\## Repository Structure



