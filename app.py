import base64
import io
import math
import os
from datetime import datetime
from functools import lru_cache

import requests
import streamlit as st
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

# Noms issus de classes.json (M1)
NOMS = {
    "akiec": "Kératose actinique / carcinome intra-épithélial",
    "bcc": "Carcinome basocellulaire",
    "bkl": "Kératose bénigne",
    "df": "Dermatofibrome",
    "mel": "Mélanome",
    "nv": "Naevus mélanocytaire",
    "vasc": "Lésion vasculaire",
}
COULEUR_RISQUE = {"bénin": "#2E8B57", "précancéreux": "#D98E04", "malin": "#C8203C"}

# Habillage du niveau de risque (affichage uniquement)
ICONE_RISQUE = {"bénin": "check", "précancéreux": "alert", "malin": "octogone"}
EXPLICATION_RISQUE = {
    "bénin": "Cette classe regroupe des lésions sans gravité en général. Une surveillance reste conseillée.",
    "précancéreux": "Cette classe regroupe des lésions qui peuvent évoluer avec le temps. Un avis médical est conseillé.",
    "malin": "Cette classe regroupe des lésions potentiellement cancéreuses. Un avis médical rapide est important.",
}
PAGES = ["Accueil", "Analyse", "Projet"]

st.set_page_config(page_title="Analyse lésions cutanées", page_icon="🔬", layout="wide",
                   initial_sidebar_state="collapsed")

# ---------------------------------------------------------------------------
# Icônes et illustrations (SVG intégrés : aucune image externe à télécharger)
# ---------------------------------------------------------------------------
ICONES = {
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "eye": '<path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/>',
    "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "alert": '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "octogone": '<polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>',
    "info": '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "search": '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>',
    "image": '<rect x="3" y="3" width="18" height="18" rx="2" ry="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/>',
    "sliders": '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>',
    "chart": '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/>',
}


def img_svg(svg, classe=""):
    """Intègre un SVG sous forme d'image (fonctionne dans st.markdown sans filtrage)."""
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img class="{classe}" alt="" src="data:image/svg+xml;base64,{b64}">'


@lru_cache(maxsize=None)
def icone(nom, couleur="#1BB5A8", taille=22):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{taille}" height="{taille}" viewBox="0 0 24 24" '
           f'fill="none" stroke="{couleur}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
           f'{ICONES[nom]}</svg>')
    return img_svg(svg, "ico")


SVG_LENTILLE = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 460 460">
<defs>
<radialGradient id="p" cx="45%" cy="40%" r="75%"><stop offset="0" stop-color="#F7DCC8"/><stop offset="1" stop-color="#DBA586"/></radialGradient>
<radialGradient id="l" cx="50%" cy="48%" r="55%"><stop offset="0" stop-color="#4E2A1E"/><stop offset=".6" stop-color="#7E4A37"/><stop offset="1" stop-color="#B07A5F"/></radialGradient>
<radialGradient id="h" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#FF3B3B" stop-opacity=".78"/><stop offset=".35" stop-color="#FFC233" stop-opacity=".6"/><stop offset=".7" stop-color="#2EE6B8" stop-opacity=".34"/><stop offset="1" stop-color="#2EE6B8" stop-opacity="0"/></radialGradient>
<linearGradient id="r" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#3FD9CB"/><stop offset="1" stop-color="#12305A"/></linearGradient>
<linearGradient id="s" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="#7CF5E8" stop-opacity="0"/><stop offset=".5" stop-color="#9BFFF2" stop-opacity=".95"/><stop offset="1" stop-color="#7CF5E8" stop-opacity="0"/></linearGradient>
<clipPath id="c"><circle cx="230" cy="230" r="178"/></clipPath>
</defs>
<style>
@keyframes balayage{0%{transform:translateY(-190px)}100%{transform:translateY(190px)}}
@keyframes respire{0%,100%{opacity:.72}50%{opacity:1}}
.sc{animation:balayage 3.8s ease-in-out infinite alternate}
.hp{animation:respire 3.2s ease-in-out infinite}
@media (prefers-reduced-motion: reduce){.sc,.hp{animation:none}}
</style>
<circle cx="230" cy="230" r="219" fill="none" stroke="#3FD9CB" stroke-opacity=".35" stroke-width="2" stroke-dasharray="2 10" stroke-linecap="round"/>
<circle cx="230" cy="230" r="200" fill="url(#r)"/>
<circle cx="230" cy="230" r="186" fill="#0B1F3A"/>
<g clip-path="url(#c)">
<rect width="460" height="460" fill="url(#p)"/>
<g fill="none" stroke="#B2805F" stroke-opacity=".32" stroke-width="1.4">
<path d="M40 120 C120 90 200 140 280 110 S400 100 430 130"/>
<path d="M30 190 C110 160 190 215 270 185 S390 178 440 205"/>
<path d="M30 290 C120 262 200 316 290 286 S400 280 440 304"/>
<path d="M40 360 C130 335 210 385 300 356 S400 352 430 372"/>
</g>
<path d="M228 148 C272 138 320 170 324 222 C330 274 292 320 238 318 C184 316 140 286 144 232 C148 186 182 154 228 148Z" fill="url(#l)"/>
<path d="M214 190 C236 178 268 190 276 214" fill="none" stroke="#2F170F" stroke-opacity=".55" stroke-width="5" stroke-linecap="round"/>
<circle cx="200" cy="262" r="9" fill="#2F170F" fill-opacity=".5"/>
<circle cx="262" cy="276" r="6" fill="#2F170F" fill-opacity=".45"/>
<ellipse cx="234" cy="234" rx="128" ry="116" fill="url(#h)" class="hp"/>
<rect class="sc" x="40" y="224" width="380" height="14" fill="url(#s)"/>
</g>
<path d="M92 160 A158 158 0 0 1 196 76" fill="none" stroke="#fff" stroke-opacity=".55" stroke-width="6" stroke-linecap="round"/>
<g stroke="#3FD9CB" stroke-width="3" stroke-linecap="round">
<line x1="230" y1="30" x2="230" y2="52"/><line x1="230" y1="408" x2="230" y2="430"/>
<line x1="30" y1="230" x2="52" y2="230"/><line x1="408" y1="230" x2="430" y2="230"/>
</g>
</svg>"""

SVG_DERMATOSCOPE = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 380">
<defs>
<linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#12305A"/><stop offset="1" stop-color="#0B1F3A"/></linearGradient>
<linearGradient id="t" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#3FD9CB"/><stop offset="1" stop-color="#0E8F85"/></linearGradient>
<radialGradient id="p" cx="45%" cy="40%" r="75%"><stop offset="0" stop-color="#F7DCC8"/><stop offset="1" stop-color="#D79D7C"/></radialGradient>
<radialGradient id="l" cx="50%" cy="50%" r="55%"><stop offset="0" stop-color="#4E2A1E"/><stop offset="1" stop-color="#A96F55"/></radialGradient>
<radialGradient id="f" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#8FD6B0" stop-opacity=".55"/><stop offset="1" stop-color="#8FD6B0" stop-opacity="0"/></radialGradient>
<clipPath id="c"><circle cx="330" cy="150" r="104"/></clipPath>
</defs>
<ellipse cx="330" cy="150" rx="190" ry="150" fill="url(#f)"/>
<g transform="rotate(-32 150 300)"><rect x="60" y="270" width="230" height="60" rx="30" fill="url(#g)"/><rect x="92" y="286" width="86" height="12" rx="6" fill="url(#t)"/><circle cx="232" cy="300" r="9" fill="#3FD9CB"/></g>
<circle cx="330" cy="150" r="124" fill="url(#g)"/>
<circle cx="330" cy="150" r="114" fill="none" stroke="url(#t)" stroke-width="6"/>
<g clip-path="url(#c)"><rect x="220" y="40" width="220" height="220" fill="url(#p)"/>
<path d="M326 96 C362 90 396 120 396 156 C396 196 362 218 326 216 C290 214 262 190 264 152 C266 120 290 100 326 96Z" fill="url(#l)"/>
<path d="M240 86 C290 70 350 100 430 78" fill="none" stroke="#B2805F" stroke-opacity=".35" stroke-width="1.4"/>
<path d="M232 210 C290 190 350 230 430 206" fill="none" stroke="#B2805F" stroke-opacity=".35" stroke-width="1.4"/></g>
<g fill="#3FD9CB"><circle cx="330" cy="38" r="4"/><circle cx="330" cy="262" r="4"/><circle cx="218" cy="150" r="4"/><circle cx="442" cy="150" r="4"/></g>
<g fill="none" stroke="#0E8F85" stroke-width="2.5" stroke-linecap="round" stroke-dasharray="3 8"><rect x="22" y="22" width="476" height="336" rx="26"/></g>
</svg>"""

SVG_PEAU = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 340">
<defs>
<linearGradient id="e" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#F5D3BE"/><stop offset="1" stop-color="#E6B396"/></linearGradient>
<linearGradient id="d" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#E9A9A0"/><stop offset="1" stop-color="#D98E8A"/></linearGradient>
<linearGradient id="h" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#F6E3A8"/><stop offset="1" stop-color="#EFD07E"/></linearGradient>
<linearGradient id="b" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#3FD9CB" stop-opacity=".85"/><stop offset="1" stop-color="#3FD9CB" stop-opacity="0"/></linearGradient>
</defs>
<rect width="560" height="340" rx="24" fill="#0B1F3A"/>
<polygon points="60,20 120,20 270,120 150,120" fill="url(#b)" opacity=".55"/>
<rect x="40" y="14" width="96" height="22" rx="11" fill="#1BB5A8"/>
<path d="M0 110 C60 98 120 124 190 110 S300 92 360 108 S480 124 560 108 L560 160 L0 160Z" fill="url(#e)"/>
<path d="M0 160 L560 160 L560 250 C480 262 420 240 340 252 S160 266 90 250 S30 246 0 252Z" fill="url(#d)"/>
<path d="M0 252 C30 246 90 264 160 252 S280 242 340 252 S480 262 560 250 L560 340 L0 340Z" fill="url(#h)"/>
<path d="M232 112 C240 82 292 78 306 108 C312 120 300 124 270 126 C246 128 228 124 232 112Z" fill="#6D3A29"/>
<g fill="#7A4533"><circle cx="150" cy="152" r="6"/><circle cx="196" cy="156" r="5"/><circle cx="300" cy="154" r="6"/><circle cx="352" cy="150" r="5"/><circle cx="410" cy="156" r="6"/></g>
<g fill="#C65C6B" opacity=".75"><circle cx="120" cy="206" r="9"/><circle cx="214" cy="214" r="7"/><circle cx="318" cy="208" r="9"/><circle cx="430" cy="212" r="7"/></g>
<g font-family="Segoe UI, Arial, sans-serif" font-size="15" font-weight="600" fill="#0B1F3A">
<text x="440" y="136">Épiderme</text><text x="440" y="204">Derme</text><text x="440" y="296">Hypoderme</text></g>
</svg>"""


def donut(confiance, couleur):
    """Anneau de confiance : l'arc se dessine tout seul à l'affichage."""
    rayon = 78
    circ = 2 * math.pi * rayon
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200" width="200" height="200">'
           f'<style>@keyframes trace{{from{{stroke-dashoffset:{circ:.1f}}}}}'
           f'.arc{{animation:trace 1.3s cubic-bezier(.2,.8,.2,1) both}}'
           f'@media (prefers-reduced-motion: reduce){{.arc{{animation:none}}}}</style>'
           f'<circle cx="100" cy="100" r="{rayon}" fill="none" stroke="#E1EAE8" stroke-width="16"/>'
           f'<circle class="arc" cx="100" cy="100" r="{rayon}" fill="none" stroke="{couleur}" stroke-width="16" '
           f'stroke-linecap="round" stroke-dasharray="{circ:.1f}" '
           f'stroke-dashoffset="{circ * (1 - max(0.0, min(1.0, confiance))):.1f}" transform="rotate(-90 100 100)"/></svg>')
    return img_svg(svg, "donut-img")


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Manrope:wght@400;500;600;700;800&display=swap');
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
:root {
    --nuit:#0B1F3A; --nuit-2:#12305A; --turq:#1BB5A8; --turq-fonce:#0E8F85; --turq-pale:#DDF3F0;
    --vert:#8FD6B0; --vert-pale:#E6F6EC; --fond:#F3F7F6; --encre:#10243C; --gris:#5B6E7E;
    --trait:#DCE6E4; --blanc:#FFFFFF;
    --ombre:0 12px 32px rgba(11,31,58,.08); --ombre-haute:0 18px 44px rgba(11,31,58,.14);
    --serif:"Fraunces", Georgia, "Times New Roman", serif;
    --sans:"Manrope", "Segoe UI", system-ui, -apple-system, Arial, sans-serif;
}
html, body, [class*="css"], .stApp { font-family:var(--sans); color:var(--encre); }
.stApp {
    background:
      radial-gradient(900px 480px at 100% -8%, rgba(27,181,168,.16), transparent 60%),
      radial-gradient(800px 460px at -8% 12%, rgba(143,214,176,.20), transparent 55%),
      var(--fond);
}
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], footer,
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] { display:none !important; }
.block-container { padding:1.4rem 2rem 2.5rem; max-width:1240px; }
img.ico { display:inline-block; vertical-align:middle; }

/* Apparition douce des blocs */
@keyframes apparition { from { opacity:0; transform:translateY(10px); } to { opacity:1; transform:none; } }
.bloc, .resultat, .chargement { animation:apparition .55s cubic-bezier(.2,.7,.2,1) both; }

/* Barre de navigation */
.marque { display:flex; align-items:center; gap:.75rem; padding:.2rem 0; margin-bottom:.9rem; }
.marque .lentille { width:38px; height:38px; border-radius:50%; flex:none;
    background:radial-gradient(circle at 50% 50%, #6A3C2C 0 18%, #D5A78A 19% 52%, #F0DCCB 53% 62%, #0B1F3A 63% 100%);
    box-shadow:0 0 0 3px var(--turq-pale), 0 0 0 4px var(--turq); }
.marque b { font-family:var(--serif); font-size:1.65rem; font-weight:600; color:var(--nuit); letter-spacing:-.01em; }
.marque small { color:var(--gris); font-size:.82rem; margin-left:.2rem; }
[data-testid="stRadio"] { margin-bottom:.9rem; }
[data-testid="stRadio"] [role="radiogroup"], [data-testid="stRadioGroup"] { justify-content:flex-end; gap:.35rem; flex-wrap:wrap; }
[data-testid="stRadio"] label { background:transparent; border:1px solid transparent; border-radius:999px;
    padding:.42rem 1.1rem; cursor:pointer; transition:background .2s ease, border-color .2s ease; }
[data-testid="stRadio"] label > div:first-child:not([data-testid="stMarkdownContainer"]) { display:none; }
[data-testid="stRadio"] label > div > div:first-child:not([data-testid="stMarkdownContainer"]) { display:none; }
[data-testid="stRadio"] label p { font-weight:600; font-size:.95rem; color:var(--gris); }
[data-testid="stRadio"] label:hover { background:var(--turq-pale); }
[data-testid="stRadio"] label:has(input:checked), [data-testid="stRadio"] label[data-selected="true"] { background:var(--nuit); }
[data-testid="stRadio"] label:has(input:checked) p, [data-testid="stRadio"] label[data-selected="true"] p { color:#fff; }

/* Titres de section */
.section-titre { font-family:var(--serif); font-weight:600; font-size:1.9rem; letter-spacing:-.01em; color:var(--nuit);
    margin:2.6rem 0 .4rem; line-height:1.15; }
.section-texte { color:var(--gris); font-size:1rem; line-height:1.6; max-width:62ch; margin:0 0 1.2rem; }
.bloc-titre { display:flex; align-items:center; gap:.6rem; font-family:var(--serif); font-weight:600; font-size:1.35rem; color:var(--nuit); margin:.1rem 0 .3rem; }
.bloc-texte { color:var(--gris); font-size:.95rem; line-height:1.55; margin:0 0 .8rem; }

/* Héros : textes */
.hero h1 { font-family:var(--serif); font-weight:600; color:#fff; font-size:clamp(2rem, 4.1vw, 3.3rem);
    line-height:1.08; letter-spacing:-.02em; margin:0; padding:.2rem 0 0; }
.hero .hero-sous { color:#C9DAEA; font-size:1.08rem; line-height:1.65; margin:1rem 0 1.4rem; max-width:52ch; }
.hero-puces { display:flex; flex-wrap:wrap; gap:.55rem; margin-top:1.2rem; }
.hero-puces span { display:inline-flex; align-items:center; gap:.45rem; color:#E7F1FA; font-size:.86rem; font-weight:600;
    background:rgba(255,255,255,.09); border:1px solid rgba(255,255,255,.18); border-radius:999px; padding:.38rem .85rem; }
.hero-visuel { display:flex; justify-content:center; align-items:center; position:relative; }
.hero-visuel img { width:100%; max-width:430px; filter:drop-shadow(0 22px 36px rgba(0,0,0,.35)); }

/* Boutons */
.stButton > button, [data-testid="stDownloadButton"] button { width:100%; border-radius:999px; font-family:var(--sans);
    font-weight:700; font-size:.98rem; padding:.72rem 1.4rem; transition:transform .18s ease, box-shadow .18s ease, background .18s ease; }
[data-testid="stBaseButton-primary"], button[kind="primary"], [data-testid="stDownloadButton"] button {
    background:linear-gradient(135deg, #1BB5A8 0%, #17A89C 55%, #3BC9A8 100%) !important; color:#fff !important;
    border:none !important; box-shadow:0 10px 24px rgba(27,181,168,.35); }
[data-testid="stBaseButton-primary"]:hover, button[kind="primary"]:hover, [data-testid="stDownloadButton"] button:hover {
    transform:translateY(-2px); box-shadow:0 14px 30px rgba(27,181,168,.45); color:#fff !important; }
[data-testid="stBaseButton-secondary"], button[kind="secondary"] { background:#fff; color:var(--nuit); border:1.5px solid var(--trait); }
[data-testid="stBaseButton-secondary"]:hover, button[kind="secondary"]:hover { transform:translateY(-2px); border-color:var(--turq); color:var(--turq-fonce); }
.stButton > button:disabled { opacity:.45; transform:none; box-shadow:none; cursor:not-allowed; }
.stButton > button:focus-visible, [data-testid="stDownloadButton"] button:focus-visible,
[data-testid="stRadio"] label:has(input:focus-visible) { outline:3px solid rgba(27,181,168,.6); outline-offset:2px; }

.stButton button p, [data-testid="stDownloadButton"] button p { font-size:1rem; font-weight:700; margin:0; color:inherit; }

/* Cartes d'information (HTML) */
.grille { display:grid; gap:1rem; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); }
.carte-info { background:#fff; border:1px solid var(--trait); border-radius:20px; padding:1.3rem 1.3rem 1.4rem;
    box-shadow:var(--ombre); transition:transform .22s ease, box-shadow .22s ease, border-color .22s ease; }
.carte-info:hover { transform:translateY(-4px); box-shadow:var(--ombre-haute); border-color:#BFE5E0; }
.carte-info .pastille { width:46px; height:46px; border-radius:14px; display:flex; align-items:center; justify-content:center;
    background:linear-gradient(135deg, var(--turq-pale), var(--vert-pale)); margin-bottom:.9rem; }
.carte-info b { display:block; font-family:var(--serif); font-size:1.2rem; font-weight:600; color:var(--nuit); margin-bottom:.3rem; }
.carte-info p { margin:0; color:var(--gris); font-size:.93rem; line-height:1.55; }
.carte-info .num { font-family:var(--serif); font-size:2.1rem; font-weight:600; color:var(--turq-fonce); line-height:1; display:block; margin-bottom:.6rem; }
.risque-carte { box-shadow:inset 0 5px 0 var(--c), var(--ombre); }
.risque-carte .pastille { background:color-mix(in srgb, var(--c) 12%, white); }
.stat b { font-size:1.55rem; margin-bottom:.1rem; }

/* Bandeau d'avertissement */
.avertissement { display:flex; gap:.8rem; align-items:flex-start; background:var(--vert-pale); border:1px solid #BFE3CE;
    border-radius:18px; padding:1rem 1.2rem; color:#1D4B35; font-size:.93rem; line-height:1.55; margin-top:2rem; }

/* Import */
.conseils { display:grid; gap:.45rem; margin:.7rem 0 1rem; }
.conseils div { display:flex; align-items:center; gap:.55rem; color:var(--encre); font-size:.92rem; }
[data-testid="stFileUploader"] section, [data-testid="stFileUploaderDropzone"] { background:linear-gradient(135deg, #F3FBF9, #EAF7F1);
    border:2px dashed var(--turq); border-radius:18px; padding:1.4rem 1rem; transition:background .2s ease, border-color .2s ease; }
[data-testid="stFileUploader"] section:hover, [data-testid="stFileUploaderDropzone"]:hover { background:var(--turq-pale); border-color:var(--turq-fonce); }
[data-testid="stFileUploader"] button { border-radius:999px; border-color:var(--turq); color:var(--turq-fonce); font-weight:600; }
.illustration { text-align:center; }
.illustration img { width:100%; max-width:520px; }
.legende-ill { color:var(--gris); font-size:.86rem; text-align:center; margin-top:.4rem; }

/* Chargement */
.chargement { display:flex; align-items:center; gap:1.1rem; background:#fff; border:1px solid var(--trait); border-radius:20px;
    padding:1.2rem 1.4rem; box-shadow:var(--ombre); margin:1rem 0; }
.chargement .anneau { width:46px; height:46px; border-radius:50%; border:5px solid var(--turq-pale); border-top-color:var(--turq);
    animation:tourne .9s linear infinite; flex:none; }
@keyframes tourne { to { transform:rotate(360deg); } }
.chargement b { display:block; font-family:var(--serif); font-size:1.2rem; color:var(--nuit); }
.chargement span { color:var(--gris); font-size:.92rem; }
@media (prefers-reduced-motion: reduce) { .chargement .anneau { animation-duration:3s; } }

/* Résultat principal */
.resultat { --fond-carte:#F6FAF9; display:flex; justify-content:space-between; align-items:center; gap:1.4rem; flex-wrap:wrap;
    background:linear-gradient(135deg, #fff 0%, var(--fond-carte) 100%); border:1px solid var(--trait); border-left:8px solid var(--c);
    border-radius:24px; padding:1.5rem 1.8rem; box-shadow:var(--ombre); margin:.4rem 0 1rem; }
@supports (background: color-mix(in srgb, red 10%, white)) {
    .resultat { --fond-carte:color-mix(in srgb, var(--c) 8%, white); }
}
.resultat-info { flex:1 1 320px; min-width:0; }
.etiquette { color:var(--gris); font-size:.9rem; font-weight:600; margin-bottom:.25rem; }
.titre { font-family:var(--serif); font-size:clamp(1.6rem, 3vw, 2.3rem); font-weight:600; line-height:1.12; letter-spacing:-.015em; color:var(--nuit); margin-bottom:.8rem; }
.badge { display:inline-flex; align-items:center; gap:.45rem; padding:.34rem 1rem .34rem .75rem; border-radius:999px; color:#fff;
    font-weight:700; font-size:.92rem; background:var(--c); }
.explication { color:var(--gris); font-size:.97rem; line-height:1.6; margin:.9rem 0 0; max-width:58ch; }
.resultat-donut { flex:none; text-align:center; }
.donut { position:relative; width:190px; height:190px; margin:0 auto; }
.donut img { width:100%; height:100%; }
.donut-texte { position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; }
.donut-texte b { font-family:var(--serif); font-size:2.6rem; font-weight:600; color:var(--c); line-height:1; font-variant-numeric:lining-nums; }
.donut-texte span { color:var(--gris); font-size:.85rem; font-weight:600; }
.seuil { color:var(--gris); font-size:.8rem; max-width:22ch; margin:.5rem auto 0; line-height:1.4; }

/* Alertes */
.alerte { display:flex; gap:.7rem; align-items:flex-start; border-radius:14px; padding:.8rem 1rem; margin-bottom:.55rem;
    font-size:.92rem; line-height:1.45; border:1px solid; }
.alerte.warn { background:#FFF6E0; border-color:#EBD08A; color:#6B4A00; }
.alerte.info { background:var(--turq-pale); border-color:#A9D9D4; color:#0B4A50; }
.alerte span:first-child { flex:none; padding-top:.05rem; }

/* Probabilités */
.nomligne { display:flex; justify-content:space-between; gap:.8rem; color:var(--encre); font-size:.92rem; margin-top:.75rem; font-variant-numeric:tabular-nums; }
.nomligne.premier { font-weight:800; }
.fond { background:#E4ECEA; border-radius:999px; height:10px; margin-top:.3rem; overflow:hidden; }
.rempli { background:linear-gradient(90deg, #A9D8D3, #8FCBC4); height:10px; border-radius:999px; animation:remplit .9s cubic-bezier(.2,.8,.2,1) both; transform-origin:left; }
.rempli.premier { background:var(--c); }
@keyframes remplit { from { transform:scaleX(0); } to { transform:scaleX(1); } }
@media (prefers-reduced-motion: reduce) { .rempli { animation:none; } }
.legende-risque { display:grid; gap:.7rem; margin-top:.6rem; }
.legende-risque div { display:flex; gap:.7rem; align-items:flex-start; color:var(--encre); font-size:.92rem; line-height:1.45; }
.legende-risque i { flex:none; width:12px; height:12px; border-radius:50%; margin-top:.3rem; background:var(--c); }
.temps { display:inline-flex; align-items:center; gap:.5rem; color:var(--gris); font-size:.92rem; font-weight:600; padding-top:.3rem; }

/* Images et curseur */
[data-testid="stImage"] img { border-radius:16px; max-height:360px; object-fit:contain; background:#0B1F3A0D; width:100%; }
[data-testid="stImageCaption"] { color:var(--gris); font-size:.88rem; text-align:center; font-weight:600; }
[data-testid="stSlider"] [role="slider"] { background-color:var(--turq) !important; box-shadow:0 0 0 5px rgba(27,181,168,.22); }
[data-testid="stSlider"] label p { color:var(--nuit); font-weight:700; font-size:.95rem; }
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] { color:var(--turq-fonce) !important; font-weight:700; }

/* Pied de page */
.pied { text-align:center; color:var(--gris); font-size:.85rem; margin-top:2.4rem; padding-top:1.2rem; border-top:1px solid var(--trait); }

@media (max-width: 768px) {
    .block-container { padding:1rem 1rem 2rem; }
    .section-titre { font-size:1.6rem; margin-top:2rem; }
    [data-testid="stRadio"] [role="radiogroup"] { justify-content:flex-start; }
    .resultat { padding:1.2rem; }
}
</style>
""", unsafe_allow_html=True)

CSS_PORTEE = """
<<P>> { background:#fff; border:1px solid var(--trait) !important; border-radius:22px !important; box-shadow:var(--ombre);
    padding:.9rem 1rem 1.3rem; animation:apparition .55s cubic-bezier(.2,.7,.2,1) both; }
<<H>> { background:linear-gradient(135deg, #0B1F3A 0%, #12305A 58%, #0E6F7A 135%) !important; border:none !important;
    border-radius:30px !important; padding:2.4rem 2.6rem !important; box-shadow:0 26px 60px rgba(11,31,58,.30);
    overflow:hidden; position:relative; animation:apparition .55s cubic-bezier(.2,.7,.2,1) both; }
<<H>>::before { content:""; position:absolute; right:-120px; top:-140px; width:520px; height:520px; border-radius:50%;
    background:radial-gradient(circle, rgba(63,217,203,.30), transparent 65%); pointer-events:none; }
<<H>> [data-testid="stBaseButton-secondary"], <<H>> button[kind="secondary"] {
    background:rgba(255,255,255,.06); color:#fff; border:1.5px solid rgba(255,255,255,.5); }
<<H>> [data-testid="stBaseButton-secondary"]:hover, <<H>> button[kind="secondary"]:hover { background:rgba(255,255,255,.16); color:#fff; border-color:#fff; }
@media (max-width: 768px) { <<H>> { padding:1.5rem 1.2rem !important; border-radius:24px !important; } }
@media (prefers-reduced-motion: reduce) { <<P>>, <<H>> { animation:none; } }
"""
SELECTEURS = [
    ('[data-testid="stVerticalBlockBorderWrapper"]:has(.panneau-marqueur)',
     '[data-testid="stVerticalBlockBorderWrapper"]:has(.hero-marqueur)'),
    ('[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .panneau-marqueur)',
     '[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hero-marqueur)'),
]
for sel_p, sel_h in SELECTEURS:
    st.markdown("<style>" + CSS_PORTEE.replace("<<P>>", sel_p).replace("<<H>>", sel_h) + "</style>",
                unsafe_allow_html=True)


def panneau(hero=False):
    """Conteneur à bordure, repéré par un marqueur invisible pour le style."""
    conteneur = st.container(border=True)
    with conteneur:
        classe = "marqueur hero-marqueur" if hero else "marqueur panneau-marqueur"
        st.markdown(f'<span class="{classe}"></span>', unsafe_allow_html=True)
    return conteneur



# ---------------------------------------------------------------------------
# Composants d'affichage (mêmes noms que la version précédente)
# ---------------------------------------------------------------------------
def carte_resultat(label, risque, confiance):
    c = COULEUR_RISQUE.get(risque, "#64748B")
    nom_icone = ICONE_RISQUE.get(risque, "info")
    explication = EXPLICATION_RISQUE.get(risque, "")
    st.markdown(
        f'<div class="resultat" style="--c:{c}"><div class="resultat-info">'
        f'<div class="etiquette">Résultat le plus probable</div>'
        f'<div class="titre">{label}</div>'
        f'<span class="badge">{icone(nom_icone, "#FFFFFF", 18)}Risque {risque}</span>'
        f'<p class="explication">{explication}</p></div>'
        f'<div class="resultat-donut"><div class="donut">{donut(confiance, c)}'
        f'<div class="donut-texte"><b>{confiance:.0%}</b><span>confiance</span></div></div>'
        f'<div class="seuil">En dessous de 60 %, le résultat est signalé comme incertain.</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def alerte(genre, texte):
    icone_alerte = icone("alert", "#8A5A00", 20) if genre == "warn" else icone("info", "#0B6A72", 20)
    st.markdown(f'<div class="alerte {genre}"><span>{icone_alerte}</span><span>{texte}</span></div>',
                unsafe_allow_html=True)


def barres(probabilites, couleur):
    html = f'<div style="--c:{couleur}">'
    for rang, (code, p) in enumerate(sorted(probabilites.items(), key=lambda x: -x[1])):
        classe = " premier" if rang == 0 else ""
        html += (f'<div class="nomligne{classe}"><span>{NOMS.get(code, code)}</span><b>{p:.1%}</b></div>'
                 f'<div class="fond"><div class="rempli{classe}" style="width:{p * 100:.1f}%"></div></div>')
    st.markdown(html + '<div style="height:.4rem"></div></div>', unsafe_allow_html=True)


def afficher_image(image, legende):
    """Affiche une image à la largeur de sa colonne (compatible avec plusieurs versions de Streamlit)."""
    try:
        st.image(image, caption=legende, use_container_width=True)
    except TypeError:
        st.image(image, caption=legende, width="stretch")


def creer_pdf(original, heat, res):
    """Fabrique le rapport PDF et renvoie son contenu."""
    tampon = io.BytesIO()
    c = canvas.Canvas(tampon, pagesize=A4)
    largeur, hauteur = A4

    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, hauteur - 50, "Rapport d'analyse de lésion cutanée")
    c.setFont("Helvetica", 10)
    c.drawString(50, hauteur - 70, "Date : " + datetime.now().strftime("%d/%m/%Y %H:%M"))

    c.drawImage(ImageReader(original), 50, hauteur - 340, width=230, height=230,
                preserveAspectRatio=True)
    c.drawString(50, hauteur - 355, "Image analysée")
    if heat is not None:
        c.drawImage(ImageReader(heat), 310, hauteur - 340, width=230, height=230,
                    preserveAspectRatio=True)
        c.drawString(310, hauteur - 355, "Carte Grad-CAM")

    y = hauteur - 395
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, y, "Résultat le plus probable : " + res["label"])
    y -= 20
    c.drawString(50, y, "Niveau de risque : " + res["risk"].upper())
    y -= 20
    c.setFont("Helvetica", 11)
    c.drawString(50, y, "Confiance du modèle : " + format(res["confidence"], ".0%"))
    if res.get("uncertain"):
        y -= 18
        c.drawString(50, y, "Attention : confiance faible, résultat incertain.")
    for w in res.get("quality_warnings", []):
        y -= 18
        c.drawString(50, y, "Qualité de l'image : " + w["message"])

    y -= 30
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Probabilités par classe :")
    c.setFont("Helvetica", 11)
    y -= 20
    for code, p in sorted(res["probabilities"].items(), key=lambda x: -x[1]):
        c.drawString(60, y, NOMS.get(code, code) + " : " + format(p, ".1%"))
        y -= 16

    c.setFont("Helvetica-Oblique", 10)
    c.drawString(50, 50, "Outil pédagogique, ne constitue pas un dispositif médical ni un diagnostic.")

    c.save()
    return tampon.getvalue()


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
def aller(page):
    st.session_state["nav"] = page


if "nav" not in st.session_state:
    st.session_state["nav"] = "Accueil"

barre_marque, barre_menu = st.columns([1, 1.15], gap="medium")
with barre_marque:
    st.markdown('<div class="marque"><div class="lentille"></div><b>Analyse lésions cutanées</b></div>', unsafe_allow_html=True)
with barre_menu:
    page = st.radio("Navigation", PAGES, horizontal=True, key="nav", label_visibility="collapsed")


def pied_de_page():
    st.markdown(
        '<div class="avertissement">' + icone("shield", "#1D4B35", 22) +
        '<div><b>Un outil pour apprendre, pas pour diagnostiquer.</b><br>'
        'Outil pédagogique, ne constitue pas un dispositif médical ni un diagnostic. '
        'Pour toute question sur votre peau, consultez un médecin ou un dermatologue.</div></div>'
        '<div class="pied">Analyse lésions cutanées</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page d'accueil
# ---------------------------------------------------------------------------
def page_accueil():
    with panneau(hero=True):
        texte, visuel = st.columns([1.1, 0.9], gap="large")
        with texte:
            st.markdown(
                '<div class="hero"><h1>Analyse lésions cutanées</h1>'
                '<p class="hero-sous">Importez une image dermoscopique : Analyse lésions cutanées propose un type de lésion, '
                'un niveau de risque et vous montre les zones qui ont guidé l’analyse. '
                'Un outil pédagogique pour comprendre, qui ne remplace jamais un médecin.</p></div>',
                unsafe_allow_html=True,
            )
            b1, b2 = st.columns(2, gap="small")
            b1.button("Commencer l'analyse", type="primary", key="cta_analyse", on_click=aller, args=("Analyse",))
            b2.button("Découvrir le projet", key="cta_projet", on_click=aller, args=("Projet",))
            st.markdown(
                '<div class="hero-puces">'
                f'<span>{icone("layers", "#7CF5E8", 16)}7 types de lésions</span>'
                f'<span>{icone("eye", "#7CF5E8", 16)}Carte Grad-CAM</span>'
                f'<span>{icone("file", "#7CF5E8", 16)}Rapport PDF</span></div>',
                unsafe_allow_html=True,
            )
        with visuel:
            st.markdown(f'<div class="hero-visuel">{img_svg(SVG_LENTILLE)}</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-titre">Trois étapes, aucune connaissance technique</div>'
                '<p class="section-texte">Déposez une image, lisez le résultat, puis vérifiez ce que le modèle a regardé.</p>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="grille bloc">'
        '<div class="carte-info"><span class="num">1</span><b>Importez</b>'
        '<p>Déposez une image dermoscopique (JPG, PNG ou TIFF) dans la zone d’import.</p></div>'
        '<div class="carte-info"><span class="num">2</span><b>Analysez</b>'
        '<p>Le modèle propose un type de lésion, un niveau de risque et sa confiance.</p></div>'
        '<div class="carte-info"><span class="num">3</span><b>Comprenez</b>'
        '<p>La carte Grad-CAM montre les zones qui ont guidé la décision.</p></div></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-titre">Ce que Analyse lésions cutanées vous apporte</div>'
                '<p class="section-texte">Chaque résultat est expliqué, pour que vous voyiez à quel point le modèle est sûr de lui.</p>',
                unsafe_allow_html=True)
    fonctions = [
        ("upload", "Import par glisser-déposer", "Déposez votre image, puis lancez l’analyse en un clic."),
        ("chart", "Sept types de lésions", "Un résultat principal et les probabilités de chaque classe, pas seulement la première."),
        ("eye", "Carte Grad-CAM", "Vérifiez que le modèle regarde bien la lésion, avec une intensité réglable."),
        ("file", "Rapport PDF", "Téléchargez l’image, la carte, le résultat, les probabilités et l’avertissement médical."),
    ]
    cartes = "".join(
        f'<div class="carte-info"><div class="pastille">{icone(n, "#0E8F85", 24)}</div><b>{t}</b><p>{d}</p></div>'
        for n, t, d in fonctions)
    st.markdown(f'<div class="grille bloc">{cartes}</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-titre">Comprendre les niveaux de risque</div>'
                '<p class="section-texte">Trois couleurs, trois niveaux. Elles décrivent la classe proposée par le modèle, pas votre situation.</p>',
                unsafe_allow_html=True)
    cartes_risque = "".join(
        f'<div class="carte-info risque-carte" style="--c:{COULEUR_RISQUE[r]}"><div class="pastille">'
        f'{icone(ICONE_RISQUE[r], COULEUR_RISQUE[r], 24)}</div><b>Risque {r}</b><p>{EXPLICATION_RISQUE[r]}</p></div>'
        for r in ("bénin", "précancéreux", "malin"))
    st.markdown(f'<div class="grille bloc">{cartes_risque}</div>', unsafe_allow_html=True)

    st.markdown('<div style="height:1.4rem"></div>', unsafe_allow_html=True)
    _, centre, _ = st.columns([1, 1, 1])
    centre.button("Commencer l'analyse", type="primary", key="cta_bas", on_click=aller, args=("Analyse",))
    pied_de_page()


# ---------------------------------------------------------------------------
# Page d'analyse
# ---------------------------------------------------------------------------
def page_analyse():
    st.markdown('<div class="section-titre" style="margin-top:1.4rem">Analyser une image</div>'
                '<p class="section-texte">Importez une image dermoscopique, lancez l’analyse, puis lisez le résultat et la carte Grad-CAM.</p>',
                unsafe_allow_html=True)

    gauche, droite = st.columns([1.05, 1], gap="large")
    with gauche:
        with panneau():
            st.markdown(f'<div class="bloc-titre">{icone("upload", "#0E8F85", 24)}Importer une image dermoscopique</div>'
                        '<p class="bloc-texte">Glissez-déposez votre fichier ou cliquez pour le choisir.</p>',
                        unsafe_allow_html=True)
            fichier = st.file_uploader("Importer une image dermoscopique",
                                       type=["jpg", "jpeg", "png", "tif", "tiff"],
                                       label_visibility="collapsed")
            st.markdown(
                '<div class="conseils">'
                f'<div>{icone("check", "#2E8B57", 18)}Image nette, sans flou</div>'
                f'<div>{icone("check", "#2E8B57", 18)}Lésion centrée et bien éclairée</div>'
                f'<div>{icone("check", "#2E8B57", 18)}Formats acceptés : JPG, PNG ou TIFF</div></div>',
                unsafe_allow_html=True,
            )
            lancer = st.button("Lancer l'analyse", type="primary", key="lancer", disabled=fichier is None)
    with droite:
        if fichier is None:
            st.markdown(
                f'<div class="illustration bloc">{img_svg(SVG_DERMATOSCOPE)}'
                '<div class="legende-ill">Une vue dermoscopique agrandit la lésion pour mieux l’observer.</div></div>',
                unsafe_allow_html=True,
            )
        else:
            with panneau():
                st.markdown(f'<div class="bloc-titre">{icone("image", "#0E8F85", 24)}Image importée</div>',
                            unsafe_allow_html=True)
                afficher_image(Image.open(io.BytesIO(fichier.getvalue())).convert("RGB"), fichier.name)

    if fichier is None:
        st.session_state.pop("analyse", None)
        pied_de_page()
        return

    donnees = fichier.getvalue()
    cle = (fichier.name, len(donnees))
    memoire = st.session_state.get("analyse")
    if memoire is not None and memoire["cle"] != cle:
        memoire = None
        st.session_state.pop("analyse", None)

    if lancer:
        zone = st.empty()
        zone.markdown(
            '<div class="chargement"><div class="anneau"></div><div><b>Analyse en cours...</b>'
            '<span>Le modèle examine l’image et prépare la carte Grad-CAM.</span></div></div>',
            unsafe_allow_html=True,
        )
        try:
            reponse = requests.post(
                f"{API_URL}/predict",
                files={"file": (fichier.name, donnees, fichier.type)},
                timeout=30,
            )
        except requests.exceptions.ConnectionError:
            zone.empty()
            st.error("API indisponible. Vérifiez qu'elle est lancée, puis réessayez.")
            st.stop()
        except requests.exceptions.Timeout:
            zone.empty()
            st.error("L'analyse prend trop de temps. Réessayez avec une autre image.")
            st.stop()
        zone.empty()

        if reponse.status_code != 200:
            try:
                message = reponse.json().get("detail", "Erreur inconnue.")
            except ValueError:
                message = "Erreur inconnue."
            st.error(f"Image refusée : {message}")
            st.stop()

        memoire = {"cle": cle, "res": reponse.json()}
        st.session_state["analyse"] = memoire

    if memoire is None:
        st.markdown(f'<div class="alerte info bloc">{icone("info", "#0B6A72", 20)}'
                    '<span>Votre image est prête. Cliquez sur « Lancer l\'analyse » pour obtenir le résultat.</span></div>',
                    unsafe_allow_html=True)
        pied_de_page()
        return

    res = memoire["res"]
    original = Image.open(io.BytesIO(donnees)).convert("RGB")
    heat = None
    if res.get("heatmap"):
        heat = Image.open(io.BytesIO(base64.b64decode(res["heatmap"]))).convert("RGB")
        heat = heat.resize(original.size)

    # --- Tableau de résultats ---
    st.markdown('<div class="section-titre">Résultat</div>', unsafe_allow_html=True)
    carte_resultat(res["label"], res["risk"], res["confidence"])
    if res.get("uncertain"):
        alerte("warn", "Confiance faible (inférieure à 60 %) : résultat incertain.")
    if res.get("mel_threshold_triggered"):
        alerte("info", "Mélanome retenu par précaution (seuil de sécurité à 10 %).")
    for w in res.get("quality_warnings", []):
        alerte("warn", "Qualité de l'image : " + w["message"])

    colonne_proba, colonne_lecture = st.columns([1.25, 1], gap="large")
    with colonne_proba:
        with panneau():
            st.markdown(f'<div class="bloc-titre">{icone("chart", "#0E8F85", 24)}Probabilités par classe</div>'
                        '<p class="bloc-texte">Toutes les hypothèses du modèle, pas seulement la première.</p>',
                        unsafe_allow_html=True)
            barres(res["probabilities"], COULEUR_RISQUE.get(res["risk"], "#1BB5A8"))
    with colonne_lecture:
        with panneau():
            st.markdown(f'<div class="bloc-titre">{icone("info", "#0E8F85", 24)}Comment lire les couleurs</div>',
                        unsafe_allow_html=True)
            st.markdown(
                '<div class="legende-risque">'
                f'<div style="--c:{COULEUR_RISQUE["bénin"]}"><i></i><span><b>Vert, bénin.</b> Lésion sans gravité en général.</span></div>'
                f'<div style="--c:{COULEUR_RISQUE["précancéreux"]}"><i></i><span><b>Orange, précancéreux.</b> Peut évoluer : avis médical conseillé.</span></div>'
                f'<div style="--c:{COULEUR_RISQUE["malin"]}"><i></i><span><b>Rouge, malin.</b> Potentiellement cancéreux : avis médical rapide.</span></div></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="temps">{icone("clock", "#5B6E7E", 18)}'
                f'Analyse réalisée en {res.get("inference_time_ms", 0) / 1000:.2f} s</div>',
                unsafe_allow_html=True,
            )

    # --- Visualisation Grad-CAM ---
    st.markdown('<div class="section-titre">Ce que le modèle a regardé</div>'
                '<p class="section-texte">La carte Grad-CAM montre les zones de l’image qui ont le plus compté. '
                'Elle permet de vérifier que le modèle regarde bien la lésion, et pas autre chose.</p>',
                unsafe_allow_html=True)
    with panneau():
        if heat is not None:
            intensite = st.slider("Intensité de la carte Grad-CAM", 0, 100, 100) / 100
            melange = Image.blend(original, heat, intensite)
            col1, col2, col3 = st.columns(3, gap="medium")
            with col1:
                afficher_image(original, "Image originale")
            with col2:
                afficher_image(heat, "Carte thermique Grad-CAM")
            with col3:
                afficher_image(melange, "Superposition : zones qui ont guidé la décision")
        else:
            afficher_image(original, "Image importée")
            alerte("info", "Carte Grad-CAM non disponible.")

    # --- Rapport PDF ---
    st.markdown('<div style="height:1rem"></div>', unsafe_allow_html=True)
    with panneau():
        texte_pdf, bouton_pdf = st.columns([2, 1.2], gap="large")
        texte_pdf.markdown(
            f'<div class="bloc-titre">{icone("file", "#0E8F85", 24)}Rapport PDF</div>'
            '<p class="bloc-texte" style="margin:0">La date, l’image, la carte Grad-CAM, le résultat, '
            'le niveau de risque, les probabilités et l’avertissement médical.</p>',
            unsafe_allow_html=True,
        )
        bouton_pdf.download_button(
            "📄 Télécharger le rapport PDF",
            data=creer_pdf(original, heat, res),
            file_name="rapport_analyse.pdf",
            mime="application/pdf",
        )
    pied_de_page()


# ---------------------------------------------------------------------------
# Page « Projet »
# ---------------------------------------------------------------------------
def page_projet():
    st.markdown('<div class="section-titre" style="margin-top:1.4rem">Découvrir le projet</div>'
                '<p class="section-texte">Analyse lésions cutanées est un projet pédagogique : il montre comment une intelligence artificielle '
                'peut analyser une image de peau, et surtout comment elle explique ce qu’elle a vu.</p>',
                unsafe_allow_html=True)
    gauche, droite = st.columns([1, 1], gap="large")
    with gauche:
        st.markdown(
            '<div class="bloc"><div class="section-titre" style="margin-top:.2rem;font-size:1.5rem">Comment ça marche</div>'
            '<p class="section-texte">Une photo dermoscopique est une vue agrandie de la peau. Le modèle la compare à des milliers '
            'd’images vues pendant son entraînement, puis propose la classe la plus probable parmi sept. '
            'La carte Grad-CAM colore les zones qui ont le plus pesé dans sa décision.</p>'
            '<p class="section-texte">Quand le modèle hésite, Analyse lésions cutanées le dit : en dessous de 60 % de confiance, '
            'le résultat est signalé comme incertain. La qualité de l’image compte aussi : une image floue peut rendre le résultat moins fiable.</p></div>',
            unsafe_allow_html=True,
        )
    with droite:
        st.markdown(f'<div class="illustration bloc">{img_svg(SVG_PEAU)}'
                    '<div class="legende-ill">Les couches de la peau, de l’épiderme à l’hypoderme.</div></div>',
                    unsafe_allow_html=True)

    st.markdown('<div class="section-titre">Le modèle en bref</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="grille bloc">'
        '<div class="carte-info stat"><div class="pastille">' + icone("layers", "#0E8F85", 24) + '</div><b>ConvNeXt-Tiny</b><p>Le réseau de neurones qui classe l’image.</p></div>'
        '<div class="carte-info stat"><div class="pastille">' + icone("chart", "#0E8F85", 24) + '</div><b>7 classes</b><p>Sept types de lésions cutanées.</p></div>'
        '<div class="carte-info stat"><div class="pastille">' + icone("image", "#0E8F85", 24) + '</div><b>HAM10000</b><p>Le jeu de données d’images dermoscopiques utilisé.</p></div>'
        '<div class="carte-info stat"><div class="pastille">' + icone("eye", "#0E8F85", 24) + '</div><b>Grad-CAM</b><p>La carte des zones qui ont guidé la décision.</p></div></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-titre">Les sept classes</div>', unsafe_allow_html=True)
    classes = "".join(
        f'<div class="carte-info"><b style="font-size:1.05rem;margin:0">{nom}</b></div>' for nom in NOMS.values())
    st.markdown(f'<div class="grille bloc">{classes}</div>', unsafe_allow_html=True)

    st.markdown('<div style="height:1.4rem"></div>', unsafe_allow_html=True)
    _, centre, _ = st.columns([1, 1, 1])
    centre.button("Commencer l'analyse", type="primary", key="cta_projet_bas", on_click=aller, args=("Analyse",))
    pied_de_page()


if page == "Accueil":
    page_accueil()
elif page == "Analyse":
    page_analyse()
else:
    page_projet()
