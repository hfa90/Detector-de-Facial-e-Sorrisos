# Detector Facial e de Sorrisos

Detecção de rostos e sorrisos em tempo real pela webcam, usando visão computacional com OpenCV.

## Funcionalidades

- Detecção de rostos, olhos e sorrisos com classificadores Haar Cascade
- Estimativa de gênero com rede neural Caffe (`cv2.dnn`)
- Tempo de permanência de cada rosto na câmera
- Informações exibidas sobre o vídeo em tempo real

## Como executar

```bash
pip install opencv-python
python camera.py
```

Pressione **q** para sair.

> O arquivo de pesos `gender_net.caffemodel` não está no repositório por causa do tamanho. Baixe o modelo de gênero (Levi & Hassner, *Age and Gender Classification using CNNs*) e coloque-o na mesma pasta de `deploy_gender.prototxt`.

## Tecnologias

Python 3 · OpenCV · Haar Cascades · DNN (Caffe)

---

<sub>Desenvolvido por [Hayden Fernandes](https://haydenfernandes.com.br) · [LinkedIn](https://www.linkedin.com/in/haydenfernandes/) · [GitHub](https://github.com/hfa90)</sub>
