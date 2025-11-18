# 🤖 Claude Context - Brazilian Pasture Synthetic Image Generator

> **Documento de Contexto para Claude AI**
> Este arquivo fornece uma visão completa do projeto para facilitar trabalhos futuros com Claude Code.

---

## 📌 Visão Geral do Projeto

### Objetivo Principal
Gerar **imagens sintéticas de pastagens brasileiras** usando **Stable Diffusion** para treinar modelos **YOLO** na detecção de plantas invasoras e análise de qualidade de pastagens.

### Stack Tecnológico
- **Diffusion Models:** Stable Diffusion 3.5 Medium (primário), SDXL (fallback)
- **Detection:** YOLOv8/v9 (ultralytics)
- **ControlNet:** Para controle preciso da geração
- **Framework:** PyTorch 2.0+ com CUDA
- **Cloud Platform:** Google Colab (otimizado para T4/V100/A100)

### Status Atual
✅ **FUNCIONAL** - O notebook principal está validado e funcionando em produção
✅ **TESTADO** - Gerou imagens usadas em apresentação real
⚠️ **EM EVOLUÇÃO** - Código modular em `src/` precisa validação

---

## 🎯 Notebook Principal (VALIDADO ✅)

**Arquivo:** `notebooks/generation/Colab_A100_GrassGeneration_100imgs.ipynb`

### Por que este notebook é especial?
- ✅ **Usado em produção** - Gerou imagens para apresentação
- ✅ **Testado e validado** - Funciona perfeitamente no Colab
- ✅ **Otimizado para A100** - Mas funciona em T4/V100
- ✅ **Fallback automático** - SD 3.5 Medium → SDXL se falhar
- ✅ **900 imagens em ~20min** - Com A100 GPU

### Fluxo de Execução (14 células)

```
1. Setup (células 2-3)
   └─ Instala: diffusers, transformers, torch, xformers

2. GPU Check (célula 4)
   └─ Ativa otimizações TF32 para A100

3. Hugging Face Login (célula 5) ⚠️ OBRIGATÓRIO
   └─ Token HF necessário para SD 3.5 Medium

4. Google Drive Mount (célula 6)
   └─ Cria: /content/drive/MyDrive/grass_mass_generation

5. Model Loading (célula 7) 🔑 CRÍTICO
   ├─ Tenta: StableDiffusion3Pipeline (SD 3.5 Medium)
   ├─ Fallback: StableDiffusionXLPipeline (SDXL)
   ├─ Otimizações: attention_slicing, xformers
   └─ Precision: FP16

6. Prompts (célula 8)
   └─ 9 configurações: 3 espécies × 3 condições

7. Config (célula 9)
   ├─ 100 imagens por tipo = 900 total
   ├─ Batch size: 5
   └─ Save frequency: a cada 10 imgs

8. Functions (célula 10)
   └─ generate_single_image(), save_image_to_drive(), cleanup_memory()

9. Main Loop (célula 11) 🚀 GERAÇÃO
   ├─ Para cada prompt (9 tipos)
   ├─ Gera 100 imagens com seeds aleatórias
   ├─ Salva no Drive com estrutura organizada
   └─ Cleanup periódico de memória

10. Summary (células 12-14)
    ├─ Relatório por espécie
    ├─ Estatísticas de parâmetros
    ├─ Grid de amostras (300 DPI)
    └─ Logs JSON + TXT
```

### Parâmetros de Geração

| Parâmetro | Valor | Variação |
|-----------|-------|----------|
| Resolution | 1024x1024 | Fixo |
| Guidance Scale | 4.5-7.0 | Aleatório |
| Steps | 28-35 | Aleatório |
| Seed | 0 a 2³² | Aleatório |
| Batch Size | 5 | A100 otimizado |

### Espécies e Condições

**3 Espécies:**
1. **Brachiaria brizantha** (Braquiária)
   - Saúde Ótima → Boa Condição → Estresse Moderado

2. **Panicum maximum** (Capim-colonião)
   - Vigor Excelente → Crescimento Adequado → Vigor em Declínio

3. **Cynodon dactylon** (Grama-bermuda)
   - Condição Premium → Qualidade Padrão → Cobertura Rarefeita

**Total: 9 combinações × 100 imagens = 900 imagens**

### Estrutura de Saída no Drive

```
grass_mass_generation/
├── brachiaria/
│   └── 2024-11-18/
│       └── execution_20241118_151600/
│           ├── brachiaria_saude_otima_20241118_151600_001_seed123456.png
│           ├── brachiaria_saude_otima_20241118_151600_002_seed789012.png
│           └── ... (300 imagens)
├── panicum/
│   └── 2024-11-18/
│       └── execution_20241118_151600/
│           └── ... (300 imagens)
├── cynodon/
│   └── 2024-11-18/
│       └── execution_20241118_151600/
│           └── ... (300 imagens)
├── generation_log_20241118_151600.json      # Metadados detalhados
├── summary_20241118_151600.txt              # Resumo legível
└── sample_grid_20241118_151600.png          # Grid de amostras
```

### Requisitos Obrigatórios ⚠️

1. **Hugging Face Account + Token**
   - Criar conta: https://huggingface.co/join
   - Gerar token: https://huggingface.co/settings/tokens
   - Aceitar licença: https://huggingface.co/stabilityai/stable-diffusion-3.5-medium

2. **Google Colab com GPU**
   - Mínimo: T4 (15GB VRAM) - Gratuito
   - Recomendado: A100 (40-80GB VRAM) - Pro+

3. **Google Drive com ~5GB livre**
   - 900 imagens × ~5MB = ~4.5GB

---

## 📁 Estrutura do Repositório

```
img-sinth/
├── 📓 notebooks/
│   ├── generation/
│   │   └── Colab_A100_GrassGeneration_100imgs.ipynb  ⭐ PRINCIPAL - FUNCIONA
│   ├── SD35_Brachiaria_Generation.ipynb              ⚠️ NÃO TESTADO
│   ├── SD35_GrassSpecies_3Levels_Generation.ipynb    ⚠️ NÃO TESTADO
│   ├── SD35_Medium_Validation.ipynb                  ⚠️ NÃO TESTADO
│   └── old/                                          ❌ LEGADO (17 notebooks)
│
├── 🐍 src/                                           ⚠️ CÓDIGO MODULAR - NÃO TESTADO
│   ├── diffusion/
│   │   ├── pipeline_manager.py         (364 linhas)
│   │   ├── prompt_engine.py
│   │   ├── controlnet_adapter.py
│   │   └── image_postprocess.py
│   ├── dataset/
│   │   ├── generator.py                (600+ linhas) - Coordenador principal
│   │   ├── quality_metrics.py
│   │   ├── augmentation.py
│   │   ├── bias_detection.py
│   │   ├── advanced_quality_control.py
│   │   └── yolo_formatter.py
│   └── training/
│       ├── yolo_trainer.py
│       ├── evaluation.py
│       └── benchmark.py
│
├── ⚙️ configs/
│   ├── model_configs.yaml              (417 linhas) - Configs YOLO completas
│   ├── generation/
│   │   └── colab_optimized.yaml        (280 linhas) - 3 perfis Colab
│   └── prompts/
│       ├── base_prompts.yaml           (132 linhas) - Templates por bioma
│       ├── species_specific.yaml
│       ├── degradation_patterns.yaml
│       └── seasonal_variations.yaml
│
├── 📚 docs/
│   ├── README.md
│   ├── CHANGELOG.md
│   └── getting-started/
│       ├── installation.md
│       └── quick-start.md
│
├── 🛠️ scripts/
│   ├── optimize_colab.py               (406 linhas) - Otimizador automático
│   └── setup_colab.py                  (157 linhas) - Setup automático
│
├── 📦 assets/
│   └── reference_images/
│
└── 📄 Root files
    ├── README.md                        (175 linhas)
    ├── requirements.txt                 (42 linhas)
    ├── agent_prompt_stable_diffusion.md (21KB) - Instruções para agentes
    └── agent_steering.md
```

---

## ⚠️ Status dos Componentes

### ✅ Componentes Validados (FUNCIONAM)
- `notebooks/generation/Colab_A100_GrassGeneration_100imgs.ipynb` - **PRODUÇÃO**
- `requirements.txt` - Dependências corretas
- `configs/prompts/` - Prompts validados
- `README.md` - Documentação geral

### ⚠️ Componentes Não Testados (USAR COM CAUTELA)
- `src/diffusion/*` - Código modular não validado
- `src/dataset/*` - Pode precisar ajustes
- `src/training/*` - Treinamento YOLO não testado
- `configs/model_configs.yaml` - Configs teóricas
- `scripts/optimize_colab.py` - Nunca executado
- Outros notebooks em `notebooks/` - Status desconhecido

### ❌ Componentes Legados (IGNORAR)
- `notebooks/old/*` - 17 notebooks antigos (backup)

---

## 🔑 Conceitos-Chave do Projeto

### 1. Por que Stable Diffusion 3.5 Medium?
- **Qualidade superior** ao SDXL para imagens realistas
- **Controle de prompts** mais preciso
- **FID Score baixo** (~0.98 em papers científicos)
- **Requer autenticação HF** mas vale a pena

### 2. Por que Fallback para SDXL?
- **SD 3.5 Medium requer token HF** (pode falhar)
- **SDXL é gratuito** sem autenticação
- **Qualidade boa o suficiente** para prototipagem
- **Transição automática** sem intervenção

### 3. Por que Google Colab?
✅ **Custo-benefício MELHOR que PC local**
- A100 40GB: ~$1.10/hora (Colab Pro+)
- RTX 4090 local: ~$1600 + energia
- T4 16GB: GRATUITO (Colab Free)

✅ **Otimizações específicas por GPU**
- T4: batch_size=8, 768x768
- V100: batch_size=16, 1024x1024
- A100: batch_size=32, 1024x1024

✅ **Setup zero** - Sem instalação local

### 4. Estrutura de Prompts
**Formato usado no notebook:**
```python
{
    'positive': "descrição detalhada da cena desejada...",
    'negative': "elementos indesejados...",
    'species': 'brachiaria|panicum|cynodon',
    'condition': 'condicao_especifica'
}
```

**Elementos-chave dos prompts:**
- "overhead view" / "aerial view" / "top-down" → Perspectiva aérea
- "natural daylight" → Iluminação realista
- "agricultural documentation" / "scientific photography" → Estilo
- Descrição detalhada da espécie e condição
- Negative prompts para evitar artifacts

### 5. Seeds e Reprodutibilidade
- Cada imagem salva com seed no filename
- Seeds aleatórias (0 a 2³²) para máxima variabilidade
- Permite regenerar imagem específica se necessário
- Logs JSON com todos parâmetros de geração

---

## 🚀 Como Usar o Projeto

### Uso Rápido (Notebook Principal)

1. **Abrir no Colab:**
   ```
   https://colab.research.google.com/github/Kiwiabacaxi/img-sinth/blob/main/notebooks/generation/Colab_A100_GrassGeneration_100imgs.ipynb
   ```

2. **Configurar GPU A100:**
   - Runtime → Change runtime type
   - Hardware accelerator: GPU
   - GPU type: A100 (ou T4 se gratuito)

3. **Executar células em ordem:**
   - Células 2-6: Setup
   - Célula 7: Load model (pode demorar 2-5min)
   - Célula 8-10: Configuração
   - **Célula 11: GERAÇÃO (15-30min)** 🚀
   - Células 12-14: Resultados e logs

4. **Verificar outputs:**
   - Google Drive → grass_mass_generation/
   - 900 imagens + logs + grid de amostras

### Personalização Rápida

**Modificar espécies/condições (célula 8):**
```python
grass_prompts = {
    'minha_especie_nova': {
        'positive': "sua descrição aqui...",
        'negative': "elementos indesejados...",
        'species': 'nome_especie',
        'condition': 'condicao'
    }
}
```

**Ajustar quantidade (célula 9):**
```python
IMAGES_PER_TYPE = 50  # Mude de 100 para 50
BATCH_SIZE = 3        # Reduza se OOM
```

**Trocar modelo (célula 7):**
```python
# Opção 1: SD 3.5 Medium (melhor qualidade, requer HF login)
MODEL_ID = "stabilityai/stable-diffusion-3.5-medium"
pipe = StableDiffusion3Pipeline.from_pretrained(...)

# Opção 2: SDXL (gratuito, boa qualidade)
MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
pipe = StableDiffusionXLPipeline.from_pretrained(...)
```

---

## 🧩 Arquitetura do Código Modular (src/)

### Pipeline de Geração Completo

```
DatasetGenerator (src/dataset/generator.py)
    │
    ├─→ PipelineManager (src/diffusion/pipeline_manager.py)
    │   ├─ load_base_pipeline() → SD 3.5 / SDXL
    │   ├─ load_controlnet_pipeline() → ControlNet (5 tipos)
    │   └─ generate_image() → Gera imagem
    │
    ├─→ PromptEngine (src/diffusion/prompt_engine.py)
    │   ├─ build_pasture_prompt() → Cria prompt
    │   └─ add_seasonal_variations() → Variações
    │
    ├─→ ControlNetAdapter (src/diffusion/controlnet_adapter.py)
    │   ├─ create_edge_map() → Canny edges
    │   ├─ create_depth_map() → Depth estimation
    │   └─ create_segmentation_mask() → Segmentation
    │
    ├─→ ImagePostProcessor (src/diffusion/image_postprocess.py)
    │   ├─ adjust_lighting() → Correção de luz
    │   ├─ enhance_realism() → Realismo
    │   └─ apply_noise() → Ruído natural
    │
    ├─→ QualityMetrics (src/dataset/quality_metrics.py)
    │   ├─ calculate_fid_score() → FID
    │   ├─ calculate_lpips_score() → LPIPS
    │   └─ evaluate_quality() → Score geral
    │
    └─→ YOLOFormatter (src/dataset/yolo_formatter.py)
        ├─ create_yolo_labels() → Annotations
        └─ split_dataset() → Train/val/test
```

### Observações Importantes

⚠️ **O código modular em `src/` NÃO foi testado!**
- Foi desenvolvido mas nunca validado
- Pode ter bugs ou incompatibilidades
- Use o notebook principal para produção
- `src/` é boa base para app standalone (veja roadmap)

✅ **O notebook principal é independente**
- Não usa código de `src/`
- Implementação inline completa
- Por isso funciona perfeitamente

---

## 📊 Configurações e YAMLs

### model_configs.yaml (417 linhas)

**8 Modelos YOLO configurados:**

| Modelo | Params | GFLOPs | mAP@0.5 | Uso |
|--------|--------|--------|---------|-----|
| yolov8n | 3.2M | 8.7 | 0.75 | Protótipo rápido |
| yolov8s | 11.2M | 28.6 | 0.82 | Geral |
| yolov8m | 25.9M | 78.9 | 0.86 | Científico |
| yolov8l | 43.7M | 165.2 | 0.89 | Pesquisa |
| yolov8x | 68.2M | 257.8 | 0.91 | Estado-da-arte |
| yolov9c | ~26M | ~102 | 0.86 | YOLOv9 médio |
| yolov9e | ~58M | ~192 | 0.89 | YOLOv9 grande |
| yolov10x | ~29M | ~160 | 0.88 | YOLOv10 máximo |

**8 Classes de Detecção:**
1. capim_gordura (Melinis minutiflora)
2. carqueja (Baccharis trimera)
3. samambaia (Pteridium aquilinum)
4. cupinzeiro
5. área_degradada
6. gramínea_nativa
7. solo_exposto
8. vegetação_lenhosa

**3 Biomas Brasileiros:**
- Cerrado (Latosolo, 0-25°, 1200-1600mm)
- Mata Atlântica (Argissolo, 5-45°, 1800-3000mm)
- Pampa (Planossolo, 0-10°, 1200-1800mm)

### colab_optimized.yaml (280 linhas)

**3 Perfis de GPU:**

```yaml
colab_free:      # T4 16GB
  batch_size: 8
  resolution: 768x768
  steps: 20

colab_pro:       # V100 32GB
  batch_size: 16
  resolution: 1024x1024
  steps: 25

colab_pro_plus:  # A100 40-80GB
  batch_size: 32
  resolution: 1024x1024
  steps: 30
```

### base_prompts.yaml (132 linhas)

**Templates por Bioma:**
- Cerrado: "red latosol soil..."
- Mata Atlântica: "argisol soil..."
- Pampa: "planosol soil..."

**5 Espécies por Bioma = 15 espécies total**

---

## 🎓 Referências Científicas

O projeto é baseado em papers peer-reviewed:

1. **Moreno et al. (2023)** - 0.91 mAP com dados sintéticos
2. **Chen et al. (2025)** - Stable Diffusion na agricultura
3. **Deng et al. (2025)** - ControlNet + YOLOv8 (FID 0.98)

**Métricas Target:**

| Métrica | Target | Baseline Literature |
|---------|--------|---------------------|
| mAP@0.5 | ≥0.85 | 0.91 (Moreno) |
| mAP@0.5:0.95 | ≥0.75 | 0.78 (Deng) |
| FID Score | ≤1.0 | 0.98 (Deng) |
| Inference | ≤15ms | 10.2ms (YOLOv8l) |

---

## 💡 Dicas para Claude AI

### Ao trabalhar com este projeto:

1. **SEMPRE use o notebook principal como referência**
   - É o único componente 100% validado
   - Ignore `src/` para geração de imagens

2. **Respeite as dependências do requirements.txt**
   - Versões específicas são importantes
   - xformers é crítico para performance

3. **Google Colab é a plataforma primária**
   - Otimizações são específicas para Colab
   - Não assuma ambiente local

4. **Seeds são críticas para reprodutibilidade**
   - Sempre salve seeds nos filenames
   - Mantenha logs detalhados

5. **Prompts devem ser em inglês**
   - Stable Diffusion funciona melhor em inglês
   - Mantenha estrutura: positive + negative

6. **Organização de arquivos é importante**
   - Estrutura hierárquica: espécie/data/execution
   - Timestamps em todos logs

7. **Memory management é crítico**
   - Cleanup periódico com gc.collect()
   - torch.cuda.empty_cache() frequente

8. **Fallbacks são essenciais**
   - SD 3.5 Medium → SDXL
   - A100 → V100 → T4
   - Sempre ter plano B

---

## 🎯 Próximos Passos (Ver roadmap.md)

1. **Validar código modular em `src/`**
2. **Criar app standalone baseado no notebook**
3. **Implementar Gradio/Streamlit UI**
4. **Deploy em Hugging Face Spaces**
5. **Treinar YOLO com imagens geradas**
6. **Benchmarking científico completo**

Para detalhes completos, veja: **`docs/roadmap.md`**

---

## 📞 Informações de Contato

- **Repositório:** https://github.com/Kiwiabacaxi/img-sinth
- **Branch Atual:** `claude/synthetic-image-generation-01AEzRf5vTxWArjcJaDM2Nyk`
- **Main Branch:** (a definir)

---

## 📝 Changelog

**2024-11-18:**
- ✅ Notebook principal validado e funcionando
- ✅ Geradas 900 imagens para apresentação
- ✅ Documentação Claude criada (claude.md)
- 📋 Roadmap de evolução criado (docs/roadmap.md)

---

**Este documento deve ser atualizado sempre que mudanças significativas forem feitas no projeto.**
