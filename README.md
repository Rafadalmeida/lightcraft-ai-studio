# LightCraft AI Studio · RAW & Impressão Pro (Nikon Z50 & Sony Alpha 7 IV)

Estúdio local unificado para **revelação RAW a 16 bits em luz linear**, **análise híbrida por AI (métricas físicas + Gemini Vision)** e **exportação Mastering para impressão fotográfica profissional** (`300 DPI`, **Chroma `4:4:4`**, **perfis ICC `sRGB` / `Adobe RGB 1998`**, **Dithering TPDF** e **TIFF 16-bit sem perdas**), com integração direta opcional ao software **LightCraft**.

---

## Como iniciar

Faz duplo clique em **`Abrir LightCraft AI Studio.bat`** (ou **`Abrir_Studio.pyw`**).

---

## Dois Modos de Utilização na Mesma Aplicação

### 1. ⚡ Conversão Direta para Impressão (1 Clique, Sem AI)
Ideal quando queres converter um cartão SD ou pasta com ficheiros da **Nikon Z50 (`.NEF`)** e da **Sony Alpha 7 IV (`.ARW` / `.AWR`)** mantendo a cor natural exata da câmara:
1. Escolhe a **Pasta de origem** e clica em **Escolher destino…** para indicar a pasta onde queres guardar os ficheiros convertidos.
2. O motor identifica automaticamente cada câmara via EXIF real, interpola as matrizes **Dual-Illuminant** ($2856\text{ K} \leftrightarrow 6504\text{ K}$), processa em espaço percetual **Oklab** (zero desvios de matiz na pele ou no céu), limpa o ruído cromático de acordo com o **ISO do disparo**, aplica **nitidez física adaptada ao papel** (*Lustre*, *Brilho* ou *Mate Fine-Art*) e exporta em **JPEG `300 DPI Chroma 4:4:4`** ou **TIFF `16-bit`**.

### 2. ✨ Fluxo Completo: Análise AI + Darkroom + Impressão / LightCraft
Ideal para eventos, interiores ou contraluzes onde queres equilibrar exposição, sombras e realces automaticamente:
1. **Passo 1 & 2 — Pasta & Análise AI**: Mede cada foto sobre o **RAW linear calibrado** (com estilo padrão *Impressão Fiel*) e agrupa cenas pela data EXIF real do RAW.
2. **Passo 3 — Rever & Darkroom**:
   - Moldura **Cinzento Neutro 18%** para avaliação fiel de luminosidade de impressão;
   - **Histograma RGB + Luminância** em tempo real e **Zebras de Papel** (alerta de branco sem tinta e preto empastado);
   - **🔍 Lupa 1:1 (100%)**: Clica em qualquer rosto/olho para veres um recorte instantâneo revelado diretamente do RAW 16-bit com a nitidez física do papel;
   - **Simulador de Papel (*Soft-Proofing*)** e **Inspetor de PPI Real** (`10×15` a `50×75 cm`).
3. **Passo 4 — Exportar & LightCraft**:
   - **Exportação Mastering 16-bit Autónoma** para qualquer pasta escolhida (funciona mesmo com o LightCraft Desktop aberto);
   - **Ponte LightCraft** para enviar ajustes não-destrutivos para a biblioteca ou gerar presets `.lcpreset` / sidecars `.xmp`.

---

## Instalação Manual / Requisitos

- **Python 3.10+**
- Dependências Python:
  ```bash
  pip install -r requirements.txt
  ```
- **(Opcional) Análise AI com Gemini Vision:** copia `config.example.json` para `config.json` (ou configura diretamente na interface) com a tua chave da Google Gemini API.
- Para arrancar a partir do terminal:
  ```bash
  python app/studio.py
  ```
- Para correr a suite de validação colorimétrica e de pré-impressão:
  ```bash
  python app/motor/test_qualidade_cor.py
  ```
