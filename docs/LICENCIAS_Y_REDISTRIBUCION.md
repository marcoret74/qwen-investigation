# Auditoría de licencias — ¿puede Aquifer publicar los artefactos cuantizados? (18 Dic 2026)

Pregunta: ¿redistribuir los artefactos `*_affine` (pesos cuantizados/derivados)
en un repo público de Hugging Face viola propiedad intelectual o licencias?

## Veredicto corto
**Publicar tal como estaba (sin licencias/avisos, con `qwen3b` bajo licencia
research y todo en un repo presentado como proyecto MIT) NO es conforme.**
Se abortó la subida, se canceló el proceso y se eliminó el repo vacío que se
había creado (`marcoretamales/aquifer`; solo tenía `.gitattributes`).
No se publicó ningún peso.

Los 7 modelos Apache-2.0/MIT **sí permiten redistribución y derivados**, pero
con obligaciones de atribución/licencia/aviso de cambios. El problema real es
**`qwen3b_affine` (Qwen2.5-3B-Instruct): licencia `qwen-research`, solo
non-commercial** con condiciones adicionales. Además, el `NOTICE` de Aquifer
dice que los pesos de terceros "no se redistribuyen aquí" y el repo de código
es MIT; subirlos a un repo sin licencias de terceros sería al menos incumplir
las condiciones de redistribución.

No es asesoría legal formal; es lectura directa de las licencias oficiales.

## Modelos de origen y licencia (fuente: fichas oficiales de HF)
| Artefacto | Modelo de origen | Licencia oficial | ¿Permite redistribuir/derivados? | Obligaciones clave |
|---|---|---|---|---|
| qwen05_affine | Qwen/Qwen2.5-0.5B-Instruct | Apache-2.0 | Sí | Copia de Apache-2.0, retener avisos, marcar archivos modificados |
| qwen15_affine | Qwen/Qwen2.5-1.5B-Instruct | Apache-2.0 | Sí | Ídem |
| qwen7b_affine | Qwen/Qwen2.5-7B-Instruct | Apache-2.0 | Sí | Ídem |
| coder15_affine | Qwen/Qwen2.5-Coder-1.5B-Instruct | Apache-2.0 | Sí | Ídem |
| r1_affine | deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B | MIT (deriva de Qwen2.5-1.5B Apache-2.0) | Sí | Incluir texto MIT de DeepSeek + Apache-2.0/Qwen y atribuciones |
| smol2_affine | HuggingFaceTB/SmolLM2-1.7B-Instruct | Apache-2.0 | Sí | Copia Apache-2.0 + atribución |
| tiny_affine | TinyLlama/TinyLlama-1.1B-Chat-v1.0 | Apache-2.0 | Sí | Copia Apache-2.0 + atribución |
| **qwen3b_affine** | **Qwen/Qwen2.5-3B-Instruct** | **Qwen Research License (`qwen-research`)** | **Solo non-commercial** | Ver abajo |

### Qwen Research License (Qwen2.5-3B-Instruct)
Texto oficial: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE
- §1.i: "Non-Commercial" = **solo fines de investigación o evaluación**.
- §2.a: licencia limitada para usar/reproducir/distribuir/crear derivados
  **FOR NON-COMMERCIAL PURPOSES ONLY**.
- §2.b: uso comercial requiere licencia aparte de Alibaba Cloud.
- §3.a: entregar copia del acuerdo a los destinatarios.
- §3.b: los archivos modificados deben llevar avisos visibles de cambios.
- §3.c: retener en un archivo `Notice` el texto:
  "Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c)
  Alibaba Cloud. All Rights Reserved."
- §4.b: si se usa para crear/entrenar/mejorar un modelo distribuido,
  mostrar "Built with Qwen" o "Improved using Qwen".
- §5.b: no concede licencia de marcas salvo uso razonable para describir.
- Ley aplicable: China, tribunales de Hangzhou.

### Apache-2.0 (Qwen 0.5B/1.5B/7B, Coder 1.5B, SmolLM2, TinyLlama) y MIT (R1)
- Apache-2.0 §4: (a) dar copia de la licencia a los receptores; (b) marcar
  archivos modificados con avisos prominentes; (c) retener avisos de
  copyright/patente/marca; si hay `NOTICE`, incluirlo. §6: sin licencia de
  marcas salvo uso razonable.
- MIT: incluir copyright y permiso en copias o porciones sustanciales.
- La cuantización/reempaquetado de pesos es una modificación/derivado; los
  archivos resultantes (weights.bin, scales.bin, embed.i8, etc.) son copias
  sustanciales modificadas del modelo original.

## Implicaciones para Aquifer
1. **Código Aquifer (MIT):** no cubre pesos de terceros. `NOTICE` y README ya
   dicen que los pesos se descargan on-demand y conservan su licencia original;
   publicarlos mezclados en un repo "Aquifer" sin licencias de terceros es
   inconsistente y no conforme.
2. **Repo público HF con todos los artefactos:** requiere, como mínimo:
   - Repo separado de modelos, con model card y `LICENSE`/`NOTICE` de cada
     upstream (Apache-2.0, MIT DeepSeek, Qwen Research para 3B).
   - Atribución clara a Qwen/Alibaba, DeepSeek, HuggingFaceTB, TinyLlama.
   - Aviso de modificaciones (cuantización int4 affine group32, embed int8,
     posible poda/otras transformaciones).
   - Para `qwen3b_affine`: restricción non-commercial explícita y avisos;
     no debe ofrecerse para uso comercial sin licencia de Alibaba Cloud.
     Alternativa segura: **no publicar `qwen3b_affine`** y dejar que el usuario
     genere su artefacto localmente desde el modelo oficial bajo su licencia.
   - No usar marcas Qwen/DeepSeek/SmolLM/TinyLlama para sugerir endoso.
3. **Subir solo `embed.i8`+`embed.s8`:** igual es redistribución de parte del
   modelo y requiere las mismas licencias; no es "solo metadata".
4. **Tokens/credenciales:** el token compartido en el chat quedó expuesto;
   debe revocarse/rotarse. No se guardó en archivos.
5. **Tokens de modelo ausentes (`smol2`, `tiny`):** además de lo anterior, la
   subida estaba incompleta.

## Recomendación
- **Abortar la publicación de pesos en HF** (ya abortado y repo eliminado).
- Mantener el enfoque actual de `NOTICE`: distribuir motor + packer/conversor
  y que cada usuario descargue los modelos oficiales aceptando sus licencias y
  genere sus artefactos locales.
- Si en el futuro se decide publicar pesos: hacerlo en repo aparte con checklist
  de licencias completo, excluir `qwen3b_affine` o limitarlo a non-commercial,
  y consultar asesoría legal antes de abrirlo.
- Los cambios locales (conversión `embed.i8` y mejoras del motor) pueden
  conservarse para uso local; no se redistribuyó nada.
