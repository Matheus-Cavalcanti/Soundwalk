# Soundwalk

Aluno: Matheus Cavalcanti de Santana\

O Soundwalk é um projeto da disciplina de Inteligência Artificial Embarcada que classifica cenas sonoras em tempo real na nRF5340 Audio DK. Uma CNN quantizada em int8, treinada com as 14 classes da AHEAD-DS, usa os últimos 3 segundos de áudio para atualizar a classificação a cada 500 ms. [Base AHEAD-DS](https://huggingface.co/datasets/hzhongresearch/ahead_ds)

Execute os comandos a partir da raiz do repositório.

## Instalar as dependências

Com o Conda instalado, crie o ambiente Python e instale as dependências do projeto.

```bash
conda create -n soundwalk python=3.11 pip
conda activate soundwalk
./ml/install-deps.sh
```

No VS Code, instale a extensão **nRF Connect for VS Code**. Na extensão, escolha **Install SDK** e selecione o **nRF Connect SDK v3.1.1** com a toolchain correspondente. Para gravar a placa, configure o SEGGER J-Link e, no Linux, as regras USB da Nordic. [Instalação do SDK e da toolchain](https://docs.nordicsemi.com/r/bundle/nrf-connect-vscode/page/get_started/quick_setup.html/installing-sdk-and-toolchain-for-the-first-time) · [Pré-requisitos para gravação](https://docs.nordicsemi.com/r/bundle/nrf-connect-vscode/page/get_started/install.html/extension-prerequisites)

Baixe a revisão do TensorFlow Lite Micro indicada pelo Zephyr desse SDK.

```bash
mkdir -p build/deps/tflite-micro
curl -fL https://codeload.github.com/zephyrproject-rtos/tflite-micro/tar.gz/8d404de73acf7687831e16d88e86e4f73cfddf8e -o build/deps/tflite-micro.tar.gz
tar -xzf build/deps/tflite-micro.tar.gz --strip-components=1 -C build/deps/tflite-micro
```

## Treinar o modelo

Com o ambiente `soundwalk` ativo, baixe a base (cerca de 3,2 GB) e treine a CNN. O modelo quantizado e os arquivos de referência ficam em `results/ahead14`.

```bash
python ml/ahead.py --keep-speech
python ml/train.py --keep-speech --model cnn
```

## Compilar o firmware

Gere o cabeçalho do modelo com o ambiente Conda ativo.

```bash
python ml/export_firmware_self_test.py --results results/ahead14 \
  --out build/soundwalk-ahead14/model_data.h
```

Abra um terminal do nRF Connect SDK v3.1.1 e volte à raiz do repositório para compilar.

```bash
west build --no-sysbuild -b nrf5340_audio_dk/nrf5340/cpuapp -d build/live14 firmware -- \
  -DEXTRA_CONF_FILE=live.conf \
  -DEXTRA_ZEPHYR_MODULES="$PWD/build/deps/tflite-micro" \
  -DUSER_CACHE_DIR="$PWD/build/zephyr-cache" \
  -DSOUNDWALK_TEST_DATA_DIR="$PWD/build/soundwalk-ahead14"
```

## Gravar na placa

Conecte a nRF5340 Audio DK pela porta USB do J-Link. No mesmo terminal do SDK, execute o comando de gravação.

```bash
west flash -d build/live14
```

Para acompanhar as predições, abra a porta serial VCOM0 a 115200 baud ou o RTT no canal 0 e procure as linhas `Cena:`.
