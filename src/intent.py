"""Small, conservative reference parser for the red/white tabletop commands."""
import re
import unicodedata

NEG=r'(?:不要|别|不许|禁止|无需|不用|请勿|不准|不必|不可以|不能|先不|不|勿)'
VERB=r'(?:拿|抓|取|碰|扔|移动|捡|夹|放|丢|操作|执行|继续|动|收|做|搬|选)'
OTHER=r'另一个|另外一个|其余|剩下'
EXCLUDE=re.compile(r'(?:'+NEG+r'|保留|留下|留着|避开|除了|不是|排除|非)[^,。;！!红白左右]{0,5}$')
KEEP=re.compile(r'^(?:色|边|侧|的|纸团|球|那个)*(?:保留|留下|留在|留着|别|不要|不抓|不拿|不动|不碰)')
SYMBOLS={'红':'red','白':'white','左':'L','右':'R'}
OPPOSITE={'red':'white','white':'red','L':'R','R':'L'}


def references(text):
    s=unicodedata.normalize('NFKC',text).casefold()
    positive=set()
    excluded=set()
    for m in re.finditer(r'[红白左右]|(?<![a-z])(?:red|white)(?![a-z])',s):
        key=SYMBOLS.get(m[0],m[0])
        prefix,suffix=(re.sub(r'\s+','',part) for part in (s[:m.start()],s[m.end():]))
        if EXCLUDE.search(prefix) or KEEP.match(suffix):
            excluded.add(key)
        else:
            positive.add(key)
    return positive,excluded


def negative_only(text):
    positive,excluded=references(text)
    if excluded & positive or (len(excluded)>1 and not positive):
        return True
    if excluded:
        return not (positive or re.search(OTHER,text))
    return bool(re.search(NEG+r'(?:再)?'+VERB,re.sub(r'\s+','',text)) and not re.search(OTHER,text))


def explicit_color(text):
    positive,excluded=references(text)
    colors=(positive-excluded)&{'red','white'}
    if len(colors)==1:
        return next(iter(colors))
    return None


def votes(text):
    positive,excluded=references(text)
    if excluded and not (positive or re.search(OTHER,text)):
        return set()
    return positive|{OPPOSITE[item] for item in excluded}
