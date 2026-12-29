#!/usr/bin/env python3
"""Kontrola webu bez sestavovacího kroku (běží v CI na každém PR).

Ověřuje: syntaxi PHP, JavaScriptu a JSON, že se každá stránka vykreslí (vestavěný server PHP, stav 200,
žádné hlášky PHP) a že místní odkazy, obrázky, styly a skripty ve stránkách vedou na existující cíl.
Skončí chybou i tehdy, když nenajde žádnou stránku.

Použití: python3 .github/kontrola/web.py [kořen webu] [--vsechny] [--bez-stranek]
  --vsechny      kontroluje všechny soubory ve složce, ne jen ty v gitu (sestavená složka)
  --bez-stranek  repozitář zatím bez webových stránek: syntaxe a místní odkazy v dokumentech
"""
import html.parser
import json
import os
import pathlib
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

VSECHNY = '--vsechny' in sys.argv
BEZ_STRANEK = '--bez-stranek' in sys.argv
KOREN = pathlib.Path(next((a for a in sys.argv[1:] if not a.startswith('--')), '.')).resolve()
# Složky, jejichž PHP soubory nejsou samostatné stránky.
NESTRANKY = {'config', 'partials', 'includes', 'inc', 'src', 'vendor', 'node_modules', 'deployment', 'tools', 'docs',
             'sablony', 'templates'}
HLASKY = re.compile(r'(<b>)?(Fatal error|Parse error|Warning|Notice|Deprecated)(</b>)?: .* on line ', re.S)
chyby = []


def soubory():
    if VSECHNY:
        return [str(p.relative_to(KOREN)) for p in sorted(KOREN.rglob('*'))
                if p.is_file() and not {'node_modules', 'vendor', '.git'} & set(p.parts)]
    out = subprocess.run(['git', '-C', str(KOREN), 'ls-files', '-z', '.'], capture_output=True, check=True).stdout
    return [f for f in out.decode('utf-8', 'surrogateescape').split('\0') if f and (KOREN / f).is_file()]


def je_stranka(cesta):
    casti = pathlib.PurePosixPath(cesta).parts
    if any(c.startswith(('_', '.')) or c in NESTRANKY for c in casti[:-1]):
        return False
    return casti[-1].endswith(('.html', '.php')) and not casti[-1].startswith(('_', '.'))


def vkladane(vse):
    """PHP soubory, které jiný soubor vkládá přes include/require, nejsou samostatné stránky."""
    cile = set()
    for f in vse:
        if not f.endswith('.php'):
            continue
        adresar = pathlib.PurePosixPath(f).parent
        text = (KOREN / f).read_text('utf-8', 'replace')
        for cil in re.findall(r'\b(?:require|include)(?:_once)?\b[^;\n]*?["\']/?([^"\'\n]+\.php)["\']', text):
            for zaklad in (adresar, pathlib.PurePosixPath('.')):
                kandidat = os.path.normpath(str(zaklad / cil))
                if kandidat != f and '/' in kandidat:
                    cile.add(kandidat)
        # Skládaná cesta („… '/admin/' . $stranka“): celá složka jsou díly jiné stránky.
        for slozka in re.findall(r'\b(?:require|include)(?:_once)?\b[^;\n]*?["\']/?([\w-]+)/["\']\s*\.', text):
            prefix = os.path.normpath(str(adresar / slozka)) + '/'
            cile.update(x for x in vse if x.startswith(prefix) and x.endswith('.php'))
    return cile


def syntaxe(vse):
    for f in vse:
        p = KOREN / f
        if f.endswith('.php'):
            r = subprocess.run(['php', '-l', str(p)], capture_output=True, text=True)
            if r.returncode:
                chyby.append(f'syntaxe PHP: {f}: {(r.stdout + r.stderr).strip()[:200]}')
        elif f.endswith(('.js', '.mjs')):
            text = p.read_text('utf-8', 'replace')
            zdroj = p
            docasny = None
            if f.endswith('.js') and re.search(r'^\s*(import|export)\s', text, re.M):
                docasny = tempfile.NamedTemporaryFile('w', suffix='.mjs', delete=False, encoding='utf-8')
                docasny.write(text)
                docasny.close()
                zdroj = pathlib.Path(docasny.name)
            r = subprocess.run(['node', '--check', str(zdroj)], capture_output=True, text=True)
            if r.returncode:
                chyby.append(f'syntaxe JavaScriptu: {f}: {next((l for l in r.stderr.splitlines() if 'Error' in l), r.stderr.strip()[-200:])[:200]}')
            if docasny:
                os.unlink(docasny.name)
        elif f.endswith('.py'):
            try:
                compile(p.read_bytes(), f, 'exec')
            except (SyntaxError, ValueError) as e:
                chyby.append(f'syntaxe Pythonu: {f}: {e}')
        elif f.endswith(('.json', '.webmanifest')):
            try:
                json.loads(p.read_text('utf-8-sig'))
            except (ValueError, UnicodeDecodeError) as e:
                chyby.append(f'neplatný JSON: {f}: {e}')


def odkazy_v_dokumentech(vse):
    """Místní odkazy v Markdownu musí vést na existující soubor. Vrátí počet zkontrolovaných dokumentů."""
    dokumenty = [f for f in vse if f.endswith('.md')]
    for f in dokumenty:
        text = re.sub(r'```.*?```|`[^`\n]*`', '', (KOREN / f).read_text('utf-8', 'replace'), flags=re.S)
        for cil in re.findall(r'\[[^\]]*\]\(<?([^)>\s]+)', text):
            if cil.startswith(('#', '/', 'mailto:')) or re.match(r'[a-z][a-z0-9+.-]*:', cil, re.I):
                continue
            if not ((KOREN / f).parent / urllib.parse.unquote(cil.split('#')[0])).exists():
                chyby.append(f'dokument {f}: odkaz „{cil}“ nikam nevede')
    return len(dokumenty)


class Odkazy(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.cile = []
        self.zaklad = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'base' and a.get('href'):
            self.zaklad = a['href']
            return
        if tag == 'link' and a.get('rel') in ('canonical', 'preconnect', 'dns-prefetch', 'alternate'):
            return
        for jmeno in ('href', 'src', 'poster'):
            if a.get(jmeno):
                self.cile.append(a[jmeno])
        for jmeno in ('srcset',):
            if a.get(jmeno):
                self.cile += [c.strip().split()[0] for c in a[jmeno].split(',') if c.strip()]


def vlozene_skripty(stranka, text):
    """Syntaxe skriptů vložených ve stránce."""
    for atributy, kod in re.findall(r'<script\b([^>]*)>(.*?)</script>', text, re.S | re.I):
        typ = re.search(r'type\s*=\s*["\']([^"\']+)', atributy)
        if 'src=' in atributy or not kod.strip() or (typ and typ.group(1) not in ('text/javascript', 'module')):
            continue
        pripona = '.mjs' if typ and typ.group(1) == 'module' else '.js'
        with tempfile.NamedTemporaryFile('w', suffix=pripona, delete=False, encoding='utf-8') as t:
            t.write(kod)
        r = subprocess.run(['node', '--check', t.name], capture_output=True, text=True)
        os.unlink(t.name)
        if r.returncode:
            chyby.append(f'stránka {stranka}: syntaxe vloženého skriptu: {next((l for l in r.stderr.splitlines() if 'Error' in l), r.stderr.strip()[-200:])[:200]}')


def cesty_v_datech(stranka, text, vykreslena):
    """Cesty k souborům zapsané v datech stránky (skript z nich skládá odkazy) musí existovat."""
    nalezene = 0
    for cil in set(re.findall(r'["\']((?![a-z]+:|//)[^"\'\s<>{}$+]*/[^"\'\s<>{}$+]*\.(?:pdf|jpe?g|png|webp|csv|docx|xlsx|pptx|mp4))["\']', text, re.I)):
        cesta = urllib.parse.unquote(cil.split('#')[0].split('?')[0])
        # Po přesměrování se relativní cesty řídí stránkou, která se opravdu vykreslila.
        zaklad = (KOREN / vykreslena).parent if not cesta.startswith('/') else KOREN
        nalezene += 1
        if not (zaklad / cesta.lstrip('/')).is_file():
            chyby.append(f'stránka {stranka}: soubor z dat stránky neexistuje: {cesta[:150]}')
    return nalezene


def volny_port():
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    return port


def nacti(url):
    try:
        with urllib.request.urlopen(url, timeout=20) as o:
            return o.status, o.headers.get('Content-Type', ''), o.read(8_000_000), o.geturl()
    except urllib.error.HTTPError as e:
        return e.code, '', e.read(200_000), url
    except Exception as e:  # noqa: BLE001
        return 0, '', str(e).encode(), url


def main():
    vse = soubory()
    syntaxe(vse)
    if BEZ_STRANEK:
        pocet = odkazy_v_dokumentech(vse)
        print(f'Zkontrolováno: {pocet} dokumentů, {len(vse)} souborů v repozitáři (syntaxe a místní odkazy).')
        if not pocet:
            print('Není co kontrolovat.')
            return 1
        for c in chyby[:60]:
            print('  -', c)
        return 1 if chyby else 0
    dily = vkladane(vse)
    stranky = [f for f in vse if je_stranka(f) and f not in dily]
    if not stranky:
        print('Nenašla se žádná stránka (.html nebo .php): kontrola by nic neověřila.')
        return 1
    port = volny_port()
    zaklad = f'http://127.0.0.1:{port}/'
    server = subprocess.Popen(['php', '-d', 'display_errors=1', '-d', 'error_reporting=E_ALL', '-S',
                               f'127.0.0.1:{port}', '-t', str(KOREN)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                socket.create_connection(('127.0.0.1', port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        overene = {}
        v_datech = 0
        for stranka in stranky:
            url = zaklad + urllib.parse.quote(stranka)
            stav, typ, telo, konecna = nacti(url)
            text = telo.decode('utf-8', 'replace')
            # Stránky chyb (404.php apod.) smějí vracet svůj stav.
            kod_v_nazvu = re.match(r'(\d{3})\.(php|html)$', pathlib.PurePosixPath(stranka).name)
            # 405 = obsluha formuláře, která správně odmítá GET (běží, jen čeká POST).
            if stav not in (200, 405) and not (kod_v_nazvu and stav == int(kod_v_nazvu.group(1))):
                chyby.append(f'stránka {stranka}: stav {stav}')
                continue
            if HLASKY.search(text):
                chyby.append(f'stránka {stranka}: hláška PHP: {re.sub("<[^>]+>", "", HLASKY.search(text).group(0))[:200]}')
            if 'html' not in typ:
                continue
            vlozene_skripty(stranka, text)
            vykreslena = urllib.parse.unquote(urllib.parse.urlparse(konecna).path).lstrip('/') or stranka
            v_datech += cesty_v_datech(stranka, text, vykreslena)
            p = Odkazy()
            p.feed(text)
            # Po přesměrování se relativní odkazy řídí cílovou adresou.
            baze = urllib.parse.urljoin(konecna, p.zaklad) if p.zaklad else konecna
            for cil in p.cile:
                cil = cil.strip()
                if not cil or cil.startswith(('#', 'mailto:', 'tel:', 'data:', 'javascript:', '//', 'sms:')) or re.match(r'[a-z][a-z0-9+.-]*:', cil, re.I):
                    continue
                if '${' in cil or '{{' in cil or "' +" in cil:
                    continue
                cele = urllib.parse.urljoin(baze, cil).split('#')[0].split('?')[0]
                if cele not in overene:
                    cesta = urllib.parse.unquote(urllib.parse.urlparse(cele).path).lstrip('/')
                    # Vestavěný server PHP místo chybějícího souboru vrátí index s kódem 200,
                    # proto se napřed ověřuje, že cíl opravdu existuje.
                    cil_na_disku = KOREN / cesta
                    if cil_na_disku.is_file():
                        kod = nacti(urllib.parse.quote(cele, safe=':/%'))[0]
                        if kod == 405:
                            kod = 200
                    elif cil_na_disku.is_dir() and any((cil_na_disku / x).is_file() for x in ('index.php', 'index.html')):
                        kod = 200
                    # Adresy bez přípony obsluhuje na hostingu přepis v .htaccess.
                    elif cesta and not pathlib.PurePosixPath(cesta).suffix and \
                            any((KOREN / (cesta.rstrip('/') + x)).is_file() for x in ('.php', '.html')):
                        kod = 200
                    else:
                        kod = 404
                    overene[cele] = kod
                if overene[cele] != 200:
                    chyby.append(f'stránka {stranka}: odkaz „{cil}“ vede na stav {overene[cele]}')
    finally:
        server.terminate()
    print(f'Zkontrolováno: {len(stranky)} stránek, {len(overene)} místních cílů, {v_datech} cest v datech stránek, '
          f'{len(vse)} souborů v repozitáři.')
    if chyby:
        print(f'Chyb: {len(chyby)}')
        for c in chyby[:60]:
            print('  -', c)
        return 1
    print('Bez chyb.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
