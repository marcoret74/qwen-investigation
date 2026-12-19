#!/usr/bin/env python3
"""Validación ampliada v2: 36 paráfrasis + 52 negativas duras para caché semántica 1536D."""
import os, struct, subprocess, ast, numpy as np

BIN = "/home/marco/source/repos/qwen-analisis/qwen-geometric/build/qwen_geometric"
MODEL = "/home/marco/source/repos/qwen-quant-lab/models/qwen15-Q4_K_M.gguf"
V31 = "/home/marco/source/repos/qwen-investigation/benchmarks/poc_steering_v3.1"
OUT = "/home/marco/source/repos/qwen-investigation/benchmarks/poc_semantic_cache_v2"
H0 = os.path.join(OUT, "h0_large")
os.makedirs(H0, exist_ok=True)

with open(os.path.join(V31, "mu_global.bin"), "rb") as f:
    MU = np.array(struct.unpack("<1536d", f.read()), dtype=np.float64)

CATALOG = ["A_contrato", "A_finiquito", "B_hipertension", "B_diabetes", "C_puntero", "C_template"]
CAT_TAGS = ["test_A_0", "test_A_1", "test_B_0", "test_B_1", "test_C_0", "test_C_1"]
CAT_PROMPTS = [
    "Explícame cómo funciona un contrato de trabajo en Chile",
    "¿Cuáles son los requisitos para un finiquito laboral?",
    "Describe los síntomas de la hipertensión",
    "¿Cuál es el tratamiento para la diabetes tipo 2?",
    "Explica qué es un puntero en C++",
    "¿Qué es un template en C++23?",
]

# Cargar set original de test_expanded.py
src = open(os.path.join(OUT, "test_expanded.py")).read()
tree = ast.parse(src)
PARA0, NEG0 = [], []
for node in tree.body:
    if isinstance(node, ast.Assign):
        for t in node.targets:
            if getattr(t, "id", None) == "PARAPHRASES":
                PARA0 = ast.literal_eval(node.value)
            if getattr(t, "id", None) == "NEGATIVES":
                NEG0 = ast.literal_eval(node.value)

PARA_NEW = [
    (0, "¿Cómo opera un contrato laboral en Chile?"),
    (0, "Define el contrato de trabajo en la legislación chilena."),
    (0, "¿Cuál es el concepto de contrato de trabajo?"),
    (0, "Háblame del contrato de trabajo en Chile."),
    (1, "¿Qué se necesita para un finiquito laboral?"),
    (1, "Explica los requisitos de un finiquito."),
    (1, "¿Qué datos debe incluir un finiquito de trabajo?"),
    (1, "¿Cuándo se exige un finiquito laboral?"),
    (2, "Síntomas de la hipertensión arterial."),
    (2, "¿Cómo se detecta la presión arterial alta?"),
    (2, "¿Qué manifestaciones tiene la hipertensión?"),
    (2, "Háblame de los síntomas de la presión alta."),
    (3, "Tratamiento de la diabetes tipo 2."),
    (3, "¿Cómo se maneja la diabetes mellitus tipo 2?"),
    (3, "¿Qué opciones terapéuticas hay para la diabetes tipo 2?"),
    (3, "¿Con qué se controla la diabetes tipo 2?"),
    (4, "¿Qué hace un puntero en C++?"),
    (4, "Definición de puntero en C++."),
    (4, "Háblame de los punteros en C++."),
    (4, "¿Cómo se usa un puntero en C++?"),
    (5, "¿Qué es una plantilla en C++23?"),
    (5, "Templates en C++23: explicación."),
    (5, "¿Para qué sirven los templates en C++23?"),
    (5, "¿Cómo se escribe un template en C++23?"),
]

NEG_NEW = [
    # mismo dominio, intención distinta, fuerte solape léxico
    ("same", "¿Qué pasa si un trabajador no firma un finiquito?"),
    ("same", "¿Cuáles son los requisitos para terminar un contrato de trabajo?"),
    ("same", "¿Qué es el contrato de trabajo a plazo fijo?"),
    ("same", "¿Qué documentos exige un contrato de trabajo?"),
    ("same", "¿Cómo se calcula la indemnización por término de contrato?"),
    ("same", "¿Qué plazo tiene un finiquito para reclamarse?"),
    ("same", "¿Qué es la diabetes mellitus tipo 1?"),
    ("same", "¿Qué síntomas tiene la diabetes tipo 2?"),
    ("same", "¿Qué efectos secundarios tiene el tratamiento para la diabetes?"),
    ("same", "¿Cómo se trata la hipertensión arterial?"),
    ("same", "¿Qué es la presión arterial y cómo se mide?"),
    ("same", "¿Cuáles son las causas de la hipertensión?"),
    ("same", "¿Qué es un template en C++17?"),
    ("same", "¿Qué es un puntero en C?"),
    ("same", "¿Cómo se libera la memoria de un puntero en C++?"),
    ("same", "¿Qué es un template variádico en C++?"),
    ("same", "¿Qué es un puntero inteligente en C++?"),
    ("same", "¿Cuál es la diferencia entre template y typename en C++?"),
    # OOD con vocabulario compartido
    ("ood", "¿Qué síntomas presenta el resfriado común?"),
    ("ood", "¿Cuál es el tratamiento para la gastritis?"),
    ("ood", "¿Cómo se define un contrato en economía?"),
    ("ood", "¿Qué es un puntero en la montaña?"),
    ("ood", "¿Cómo se usa una plantilla de Excel?"),
    ("ood", "¿Qué es un template en diseño web?"),
    ("ood", "¿Qué es la hipertensión pulmonar?"),
    ("ood", "¿Cómo se controla la diabetes en gatos?"),
    ("ood", "¿Qué es el contrato social de Rousseau?"),
    ("ood", "¿Qué documentos se necesitan para viajar a Europa?"),
]


def dump_h0(tag, prompt):
    path = os.path.join(H0, tag + ".bin")
    if not os.path.exists(path) or os.path.getsize(path) != 1536 * 4:
        env = os.environ.copy()
        env["QGEO_STEER_DUMP_H0"] = path
        subprocess.run(
            [BIN, prompt, "--model", MODEL, "--chat", "-t", "0", "-n", "1",
             "--steer-domain", "A", "--steer-alpha", "0", "--steer-threshold", "0"],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
    with open(path, "rb") as f:
        return np.array(struct.unpack("<1536f", f.read()), dtype=np.float64)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


cat_vecs = []
for tag in CAT_TAGS:
    with open(os.path.join(V31, "h0", tag + ".bin"), "rb") as f:
        cat_vecs.append(unit(np.array(struct.unpack("<1536f", f.read()), dtype=np.float64) - MU))
cat_vecs = np.stack(cat_vecs)

print("Extrayendo h0 set original (reutiliza h0/)...", flush=True)
para = []
for idx, p in PARA0:
    h = unit(dump_h0(f"old_para_{len(para)}", p) - MU)
    para.append((idx, p, cat_vecs @ h))
negs = []
for typ, p in NEG0:
    h = unit(dump_h0(f"old_neg_{len(negs)}", p) - MU)
    negs.append((typ, p, cat_vecs @ h))

print("Extrayendo h0 set nuevo...", flush=True)
for idx, p in PARA_NEW:
    h = unit(dump_h0(f"new_para_{len(para)}", p) - MU)
    para.append((idx, p, cat_vecs @ h))
for typ, p in NEG_NEW:
    h = unit(dump_h0(f"new_neg_{len(negs)}", p) - MU)
    negs.append((typ, p, cat_vecs @ h))

np.save(os.path.join(OUT, "large_para.npy"), np.array([s for _, _, s in para]))
with open(os.path.join(OUT, "large_para_prompts.tsv"), "w") as f:
    for idx, p, s in para:
        f.write(f"{idx}\t{p}\n")
with open(os.path.join(OUT, "large_neg_prompts.tsv"), "w") as f:
    for typ, p, s in negs:
        f.write(f"{typ}\t{p}\n")

# Re-evaluar con la misma regla híbrida que el C++ (stem+sinónimos+3 bandas)
# Se recalcula con la función Python de test_expanded; se guardan scores para C++ checks.
print(f"Listo: {len(para)} paráfrasis, {len(negs)} negativas. Scores guardados.")
