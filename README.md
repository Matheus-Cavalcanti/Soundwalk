# Soundwalk

O Soundwalk classifica a cena sonora a cada 500 ms usando o último segundo de áudio. O objetivo final é executar a extração de características e a inferência localmente na nRF5340 Audio DK. Esta primeira versão tem um experimento de treino e quantização no PC e um firmware de diagnóstico do microfone.

## Qual modelo testar primeiro

| Modelo | Arquitetura | Parâmetros | MACs por janela¹ |
| --- | --- | ---: | ---: |
| Linear | Média temporal de cada faixa mel e camada densa | 264 | 256 |
| DS-CNN | Convolução inicial e dois blocos com convolução depthwise 3×3 e pointwise 1×1 | 1.856 | 56.224 |
| **CNN** | Três convoluções 3×3 convencionais | 9.944 | 253.408 |

¹ Estimativa para convoluções e camada densa. O custo da FFT, do log-mel, do pooling e da execução na placa é medido à parte.

A CNN é a primeira candidata para embarcar pelo resultado do piloto. A DS-CNN serve para medir o efeito de reduzir o custo da inferência. O critério de seleção no script é o macro-F1 do modelo int8 no conjunto de validação, com desempate pelo tamanho do `.tflite`. O artigo da base usa OpenYAMNet, com 3,7 milhões de parâmetros. Cerca de 3,7 MB só de pesos com um byte por parâmetro ultrapassaria o 1 MB de flash interna. [Artigo da AHEAD-DS](https://arxiv.org/abs/2508.10360) · [Hardware Nordic](https://docs.nordicsemi.com/r/bundle/ug_nrf5340_audio/page/ug/nrf5340_audio/intro.html?contentId=oCo~EdQxRWvFhYqkd~n0tg)

## Dados e avaliação

A AHEAD-DS fornece 9.968 clipes de 10 s em WAV mono PCM16 a 16 kHz. O primeiro experimento usa oito classes de ambiente. As seis variantes `speech_in_*` passam a ter o rótulo da cena correspondente. Por exemplo, `speech_in_music` e `music` viram `music`. As duas classes `cocktail_party` e `interfering_speakers` são mantidas e têm definições auditivas distintas no artigo. `quiet_indoors` representa o ambiente interno de fundo, inclusive quando há fala na versão misturada. [Cartão da AHEAD-DS](https://huggingface.co/datasets/hzhongresearch/ahead_ds)

O treino recorta cinco janelas de 1 s por clipe e aplica variação de ±6 dB no log-mel. O peso das classes no treino compensa o desbalanceamento. As dez janelas de cada clipe de validação e teste usam ganho nominal. Os CSVs preservam os splits oficiais e o código verifica se algum nome de arquivo reaparece. Para avaliar generalização fora da base, capture sessões separadas na Audio DK e mantenha todos os trechos de uma mesma sessão juntos. A separação por nome do WAV verifica a divisão por clipe. Uma auditoria por fonte ou sessão original exige metadados de origem.

O relatório compara macro-F1, acurácia, F1 por classe e matriz de confusão. A decisão por clipe usa a média dos logits das dez janelas. O campo `window_macro_f1_against_clip_labels` mede a concordância em 1 s com o rótulo do clipe inteiro, que pode ser impreciso para alguns trechos. A seleção e a calibração int8 usam, respectivamente, a validação e amostras do treino. O teste é avaliado para o modelo selecionado. A licença declarada pelo repositório da base é CC BY-SA 4.0. [Quantização inteira com amostras representativas](https://developers.google.com/edge/litert/conversion/tensorflow/quantization/post_training_integer_quant) · [Arquivos e licença da AHEAD-DS](https://huggingface.co/datasets/hzhongresearch/ahead_ds/tree/main)

## Executar no PC

Use Python 3.11. A base completa ocupa cerca de 3,19 GB. Comece com a versão curta para validar a cadeia de download, treino e exportação.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r ml/requirements.txt
python ml/ahead.py --limit 8
python ml/train.py --limit 8 --epochs 5 --out results/quick
```

Para o experimento completo, use a mesma pasta de dados e o diretório padrão de resultados.

```bash
python ml/ahead.py
python ml/train.py
```

O download retoma pelos arquivos ausentes. O treino gera `metrics.json`, os modelos `.keras` e `.tflite`, e `reference.npz` com 16.000 amostras PCM sintéticas e os valores de referência do pré-processamento e da inferência. O modelo recebe `[1, 98, 32, 1]` int8. O pré-processamento usa Hann de 25 ms, passo de 10 ms, FFT de 512, espectro de potência, 32 filtros mel entre 60 Hz e 8 kHz, e escala o log-mel de −80 a 0 dB para `[0,1]`. A quantização de entrada e saída usa a escala e o ponto zero do `.tflite`.

### Resultado do piloto

O piloto usou 192 clipes reais, com 8 exemplos por cena em cada split e até 20 épocas. Os três `.tflite` foram executados no PC e têm tensores int8 e int32. A CNN alcançou macro-F1 de 0,477 na validação, seguida pelo modelo linear com 0,152 e pela DS-CNN com 0,139. Na amostra de teste de 64 clipes, a CNN int8 alcançou macro-F1 de 0,535 e acurácia de 59,4%. Em janelas individuais de 1 s, a concordância com o rótulo do clipe equivaleu a macro-F1 de 0,466. Use esses números para decidir qual arquitetura integrar primeiro. O ranking e o desempenho em campo têm de ser avaliados com mais gravações.

## Compilar o diagnóstico do microfone

O alvo é `nrf5340_audio_dk/nrf5340/cpuapp`. O código usa o CS47L63 para configurar o microfone PDM da placa e lê PCM 16-bit por I²S com blocos de 10 ms. A configuração reutiliza o driver e as tabelas de registradores disponibilizados no nRF Connect SDK v3.1.1. [Microfone da Audio DK](https://docs.nordicsemi.com/r/bundle/ug_nrf5340_audio/page/ug/nrf5340_audio/hw_microphone.html?contentId=_fVi4CW46R7syrIc8gFHJg) · [Caminho do áudio no exemplo da Nordic](https://devzone.nordicsemi.com/f/nordic-q-a/124933/how-to-implement-audio-loopback-mic-headphone-on-nrf5340-audio-dk)

```bash
west build --no-sysbuild -b nrf5340_audio_dk/nrf5340/cpuapp -d build/capture firmware
west flash -d build/capture
```

A UART em 115200 baud deve registrar cerca de 16.000 amostras por canal a cada segundo, picos PCM que respondam a um som próximo do microfone e o contador de perdas. O build de captura consumiu 48.088 B de flash e 17.232 B de RAM. A gravação do firmware e o sinal do microfone ainda precisam ser validados na placa.

## Integração e critérios de aceite

1. **Validar a captura.** Confirme qual canal I²S carrega o microfone e verifique se a amplitude responde à fonte sonora. Use esse canal para o buffer mono. O segundo de PCM16 ocupa 32.000 B. Separe a captura da inferência para que a fila não fique bloqueada.
2. **Validar o processamento embarcado.** Implemente o log-mel com CMSIS-DSP e compare a entrada e a saída int8 com `reference.npz`. Integre um módulo TFLite Micro compatível com o SDK instalado e habilite CMSIS-NN. O manifesto padrão do NCS v3.1.1 instalado para este projeto não lista `tflite-micro`. [Exemplo TFLite Micro do Zephyr](https://docs.zephyrproject.org/latest/samples/modules/tflite-micro/hello_world/README.html) · [CMSIS-NN](https://arm-software.github.io/CMSIS-NN/latest/index.html)
3. **Medir em tempo real.** Gere uma previsão a cada 500 ms após preencher o primeiro segundo do buffer. Meça separadamente o p50, p95 e máximo do log-mel, da inferência e do processamento total. Use p95 abaixo de 100 ms como meta inicial e verifique se o processamento sempre termina antes do próximo passo de 500 ms. Rode por pelo menos dez minutos e registre janelas atrasadas, perdas de áudio, flash total, RAM estática e pico de ocupação de pilha. Em uma troca de cena, meça também quanto tempo a saída leva para se estabilizar.
4. **Verificar a transferência para o microfone da placa.** Grave ou anote sessões com ambientes independentes e evite usar trechos de uma mesma gravação em ajuste e teste. Reporte o macro-F1 em campo, com o número de sessões e a matriz de confusão. Se houver confusão recorrente entre `in_vehicle` e `in_traffic`, compare uma janela de 2 s usando o mesmo passo de 500 ms e meça o efeito no atraso de troca de cena.
