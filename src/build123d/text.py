"""
build123d font and text objects

name: text.py
by:   jwagenet
date: July 28th 2025

desc:
    This python module contains font and text objects: a database of the
    fonts installed on the system (and the fonts bundled with build123d),
    the glyph outlines of a font, and the layout of a string of text.

    Fonts are read with fontTools. Glyphs are read as FreeType reads an
    unhinted outline at 4800 pixels to the em, and laid out as OpenCASCADE's
    text formatter lays them out, so that text has the same shape, size and
    position on any kernel.

"""

from __future__ import annotations

import glob
import logging
import math
import os
import platform
import sys
from dataclasses import dataclass, field
from typing import Iterator

from fontTools.pens.pointPen import AbstractPointPen  # type: ignore
from fontTools.pens.transformPen import TransformPointPen  # type: ignore
from fontTools.ttLib import (  # type: ignore
    TTFont,
    TTLibError,
    TTLibFileIsCollectionError,
    ttCollection,
)

from build123d.build_enums import FontStyle, TextAlign

logger = logging.getLogger("build123d")

# Kept for code that indexed a font's paths by aspect: the styles are their
# own keys.
FONT_ASPECT = {style: style for style in FontStyle}

FONT_EXTENSIONS = ("ttf", "otf", "ttc")
_STYLE_ORDER = (
    FontStyle.REGULAR,
    FontStyle.BOLD,
    FontStyle.BOLDITALIC,
    FontStyle.ITALIC,
)


@dataclass(frozen=True)
class FontInfo:
    """Representation for registered font.

    A registered font has a file for each of the styles it lists.
    """

    name: str
    styles: tuple[FontStyle, ...]

    def __repr__(self) -> str:
        style_names = tuple(s.name for s in self.styles)
        return f"Font(name={self.name!r}, styles={style_names})"


@dataclass
class SystemFont:
    """A font known to the FontManager: one name, a file for each style.

    Args:
        name (str): the name of the font, e.g. "DejaVu Sans"
        single_stroke (bool, optional): the strokes of the font are open
            lines rather than outlines. Defaults to False.
    """

    name: str
    single_stroke: bool = False
    _files: dict[FontStyle, tuple[str, int]] = field(default_factory=dict, repr=False)

    @property
    def key(self) -> str:
        """The name the font is looked up by (font names match in any case)"""
        return self.name.lower()

    @property
    def styles(self) -> tuple[FontStyle, ...]:
        """The styles the font has a file for"""
        return tuple(style for style in _STYLE_ORDER if style in self._files)

    def has_style(self, style: FontStyle) -> bool:
        """True when the font has a file for ``style``"""
        return style in self._files

    def path(self, style: FontStyle) -> str:
        """The file of ``style``, or "" when the font has none"""
        return self._files.get(style, ("", 0))[0]

    def face_index(self, style: FontStyle) -> int:
        """The position of ``style``'s font within its file: the font of a
        collection in the low 16 bits, the named instance of a variable font
        (numbered from 1) above them."""
        return self._files.get(style, ("", 0))[1]

    def set_path(self, style: FontStyle, path: str, face_index: int = 0):
        """Use the font at ``face_index`` of the file ``path`` for ``style``"""
        self._files[style] = (path, face_index)

    def file_for(self, style: FontStyle) -> tuple[str, int, bool]:
        """The file to draw ``style`` with: its path, face index, and whether
        the italic has to be made by slanting an upright style.

        A missing italic is slanted from the bold or regular style, any other
        missing style is drawn with the regular one, or any the font has.
        """
        if style in self._files:
            return (*self._files[style], False)
        if style in (FontStyle.ITALIC, FontStyle.BOLDITALIC):
            if style == FontStyle.BOLDITALIC and FontStyle.BOLD in self._files:
                return (*self._files[FontStyle.BOLD], True)
            if FontStyle.REGULAR in self._files:
                return (*self._files[FontStyle.REGULAR], True)
        if FontStyle.REGULAR in self._files:
            return (*self._files[FontStyle.REGULAR], False)
        for candidate in FontStyle:
            if candidate in self._files:
                return (*self._files[candidate], False)
        return ("", 0, False)


# Font names tried, in order, for generic and well known names; the sans
# serif list is also what an unknown name falls back to.
_MONO = ["courier new"]
_SERIF = ["times new roman"]
_SANS = ["arial"]
if sys.platform not in ("win32", "cygwin", "darwin"):  # X11
    _SERIF += ["times", "freeserif", "dejavu serif"]
    _SANS += ["helvetica", "freesans", "dejavu sans"]
    _MONO += ["freemono", "dejavu sans mono"]


def _default_aliases() -> dict[str, list[tuple[str, FontStyle | None]]]:
    aliases: dict[str, list[tuple[str, FontStyle | None]]] = {}
    for alias in ("mono", "courier", "monospace"):
        aliases[alias] = [(name, None) for name in _MONO]
    for alias in ("rock", "sansserif", "sans-serif", "sans", "arial"):
        aliases[alias] = [(name, None) for name in _SANS]
    for alias, style in (
        ("times", None),
        ("serif", None),
        ("times-roman", None),
        ("times-bold", FontStyle.BOLD),
        ("times-italic", FontStyle.ITALIC),
        ("times-bolditalic", FontStyle.BOLDITALIC),
    ):
        aliases[alias] = [(name, style) for name in _SERIF]
    aliases["symbol"] = [("symbol", None)]
    aliases["iris"] = [("lucida console", None)]
    return aliases


class FontManager:
    """The fonts text can be drawn with.

    One database is shared by every FontManager of a process: it is filled
    with the fonts installed on the system and the fonts bundled with
    build123d the first time a FontManager is made, and fonts registered
    through any instance are seen by all.
    """

    bundled_path = "data/fonts"
    # Relief SingleLine, by the Relief SingleLine Project Authors (OFL 1.1),
    # rebuilt from its source without the conventions its TrueType export
    # needs: every stroke is one open or closed path of cubic curves with
    # true corners and exactly smooth joints, which the kernel offsets and
    # fuses cleanly. tools/clean_singleline_font.py makes it.
    bundled_fonts = [
        (
            "Relief SingleLine Clean",
            "reliefsinglelineclean/ReliefSingleLineClean-Regular.otf",
            True,
        )
    ]

    # the database, shared by all instances
    _fonts: dict[str, SystemFont] = {}
    _aliases: dict[str, list[tuple[str, FontStyle | None]]] = _default_aliases()
    _scanned = False

    def __init__(self):
        """Initialize FontManager

        The system fonts are found the first time a FontManager is made, and
        the bundled fonts are added whenever they are missing.
        """
        if not FontManager._scanned:
            FontManager._scanned = True
            self._scan_system_fonts()

        # the "singleline" alias is the canary for the bundled fonts
        if "singleline" not in FontManager._aliases:
            working_path = os.path.dirname(os.path.abspath(__file__))
            for font in self.bundled_fonts:
                font_path = os.path.normpath(
                    os.path.join(working_path, self.bundled_path, font[1])
                )
                self.register_font(font_path, single_stroke=font[2])
            self.add_font_alias("singleline", "Relief SingleLine Clean")

    # ---- the database ----

    def clear(self):
        """Forget every font, and the "singleline" alias of the bundled font.
        ``register_system_fonts`` finds the system fonts again, and the next
        FontManager made adds the bundled fonts back."""
        FontManager._fonts.clear()
        FontManager._aliases.pop("singleline", None)

    def add_font_alias(self, alias: str, font_name: str):
        """Let ``alias`` find the font ``font_name`` (after any font the alias
        already names)"""
        names = FontManager._aliases.setdefault(alias.lower(), [])
        if (font_name.lower(), None) not in names:
            names.append((font_name.lower(), None))

    def remove_font_alias(self, alias: str, font_name: str | None = None):
        """Stop ``alias`` from finding ``font_name``, or any font when None"""
        names = FontManager._aliases.get(alias.lower())
        if names is None:
            return
        if font_name is not None:
            names[:] = [n for n in names if n[0] != font_name.lower()]
        if font_name is None or not names:
            del FontManager._aliases[alias.lower()]

    def font_aliases(self) -> list[str]:
        """The aliases font names are looked up through"""
        return sorted(FontManager._aliases)

    def available_fonts(self) -> list[FontInfo]:
        """Get list of available fonts by name and available styles (also called aspects)"""
        font_list = [FontInfo(f.name, f.styles) for f in FontManager._fonts.values()]
        font_list.sort(key=lambda x: x.name)
        return font_list

    def check_font(self, path: str) -> SystemFont | None:
        """The font in the file at ``path``, without registering it; None if
        there is no readable font there"""
        if not os.path.isfile(path):
            return None
        try:
            fonts = self._font_faces_of(path)
        except Exception:  # pylint: disable=broad-except
            return None
        return fonts[0] if fonts else None

    def find_font(self, name: str, style: FontStyle) -> SystemFont | None:
        """Find font in FontManager library by name and style.

        A name the database doesn't have is looked up through the aliases
        ("Arial" finds FreeSans or DejaVu Sans on Linux), and failing that the
        default sans serif font or any font is used, with a warning. None only
        when no font is registered at all.
        """
        return self._find(name, style)[0]

    def _find(
        self, name: str, style: FontStyle
    ) -> tuple[SystemFont | None, FontStyle]:
        """The font for ``name`` and the style to draw it in (an alias such as
        "times-bold" names a style of its own)"""
        fonts = FontManager._fonts
        key = name.lower()
        font = fonts.get(key)
        if font is not None:
            return font, style

        for aliases in (FontManager._aliases.get(key), FontManager._aliases["sans"]):
            if not aliases:
                continue
            best = False
            for alias, alias_style in aliases:
                candidate = fonts.get(alias)
                if candidate is None:
                    continue
                if font is None:
                    font = candidate
                if alias_style is not None and candidate.has_style(alias_style):
                    font, style, best = candidate, alias_style, True
                    break
                if alias_style is None and candidate.has_style(style):
                    font, best = candidate, True
                    break
            if best or font is not None:
                break

        if font is None and fonts:
            font = next(iter(fonts.values()))
        if font is None:
            return None, style
        if not font.has_style(style) or (key and key != font.key):
            logger.warning(
                "unable to find font '%s' [%s]; '%s' is used instead",
                name,
                style.name.lower(),
                font.name,
            )
        return font, style

    def register_font(
        self, path: str, override: bool = False, single_stroke: bool = False
    ) -> list[str]:
        """Register all font faces in a font file and return font face names."""
        try:
            system_fonts = self._font_faces_of(path)
        except TTLibError as err:
            logger.warning("Failed to load font file '%s': %s", path, err)
            return []

        font_faces = []
        for font in system_fonts:
            font_faces.append(font.name)
            font.single_stroke = font.single_stroke or single_stroke
            self._register(font, override)

        return font_faces

    def _register(self, font: SystemFont, override: bool) -> bool:
        """Add ``font`` to the database, or its styles to the font of the same
        name; a style the font already has is replaced only if ``override``"""
        old = FontManager._fonts.get(font.key)
        if old is None:
            FontManager._fonts[font.key] = font
            return True
        same_files = True
        for style in font.styles:
            if old.has_style(style) and (
                old.path(style),
                old.face_index(style),
            ) == (font.path(style), font.face_index(style)):
                continue
            same_files = False
            if override or not old.has_style(style):
                old.set_path(style, font.path(style), font.face_index(style))
            else:
                return False
        if override or (same_files and font.single_stroke):
            # the same files registered again as single stroke are taken so
            old.single_stroke = font.single_stroke
        return True

    def _font_faces_of(self, path: str) -> list[SystemFont]:
        """Every font face of a font file"""
        _, ext = os.path.splitext(path)
        if ext.strip(".").lower() == "ttc":  # pragma: no cover
            fonts = ttCollection.TTCollection(path, lazy=True)
        else:
            try:
                fonts = [TTFont(path, lazy=True)]
            except TTLibFileIsCollectionError:
                # Some files carry a .ttf extension but actually contain a
                # TrueType Collection; fall back to loading them as one.
                fonts = ttCollection.TTCollection(path, lazy=True)

        # FontTools may defer parsing tables until they are accessed, so
        # extract every face before registering any of them. A font's
        # position in its file is what selects it when the text is drawn.
        return [
            face
            for face_index, font in enumerate(fonts)
            for face in self._get_font_faces(font, path, face_index)
        ]

    def register_folder(
        self, path: str, override: bool = False, single_stroke: bool = False
    ) -> list[str]:
        """Register all fonts in a folder"""
        font_faces: list[str] = []
        for ext in FONT_EXTENSIONS:
            search = os.path.join(os.path.normpath(path), "*" + ext)
            results = glob.glob(search)
            for result in results:
                if os.path.isfile(result):
                    font_faces += self.register_font(result, override, single_stroke)
        return list(set(font_faces))

    @staticmethod
    def system_font_folders() -> list[str]:
        """The folders searched for the fonts installed on the system"""
        if platform.system() == "Windows":  # pragma: no cover
            windows = os.environ.get("WINDIR", "C:/Windows")
            paths = [
                os.path.join(windows, "Fonts"),
                os.path.expandvars("%LOCALAPPDATA%/Microsoft/Windows/Fonts"),
            ]
        elif platform.system() == "Darwin":  # pragma: no cover
            # macOS
            paths = [
                "/System/Library/Fonts",
                "/System/Library/Fonts/Supplemental",
                "/Library/Fonts",
                "/Library/Fonts/Supplemental",
                os.path.expanduser("~/Library/Fonts"),
            ]
        else:  # Linux / Unix
            base_paths = [
                "/system/fonts",
                "/usr/share/fonts",
                "/usr/local/share/fonts",
                os.path.expanduser("~/.fonts"),
                os.path.expanduser("~/.local/share/fonts"),
            ]
            paths = [
                root
                for path in base_paths
                if os.path.exists(path)
                for root, _, _ in sorted(os.walk(path))
            ]
        return [path for path in paths if os.path.isdir(path)]

    def register_system_fonts(self):
        """Register the fonts installed on the system, named as ``register_font``
        names them"""
        for path in self.system_font_folders():
            self.register_folder(path)

    def _scan_system_fonts(self):
        """Add the fonts installed on the system to the database, named as the
        system's font tools name them: the family and style names FreeType
        reads, less the words for the regular, bold and italic styles (and
        "Book" and "Oblique", taken for "Regular" and "Italic")."""
        if platform.system() == "Windows":  # pragma: no cover
            self.register_system_fonts()
            return
        for path in self.system_font_folders():
            for ext in FONT_EXTENSIONS:
                for result in sorted(glob.glob(os.path.join(path, "*." + ext))):
                    if not os.path.isfile(result):
                        continue
                    try:
                        _, file_ext = os.path.splitext(result)
                        if file_ext.lower() == ".ttc":
                            fonts = ttCollection.TTCollection(result, lazy=True)
                        else:
                            fonts = [TTFont(result, lazy=True)]
                        faces = [
                            face
                            for index, font in enumerate(fonts)
                            for face in _system_font_faces(font, result, index)
                        ]
                    except Exception:  # pylint: disable=broad-except
                        # an unreadable file in a system folder is no error
                        continue
                    for face in faces:
                        self._register(face, False)

    def _get_font_faces(
        self, ft_font: TTFont, path: str, face_index: int = 0
    ) -> list[SystemFont]:
        """Extract font info from font files and return list of font object.

        Args:
            ft_font (TTFont): one font of the file
            path (str): the font file
            face_index (int, optional): position of the font within a font
                collection. Defaults to 0.
        """

        family, sub, preferred, preferred_sub = "", "", "", ""
        for record in ft_font["name"].names:
            try:
                value = record.toUnicode()
            except UnicodeDecodeError:
                continue

            if record.nameID == 1 and family == "":
                family = value
            elif record.nameID == 2 and sub == "":
                sub = value
            elif record.nameID == 16 and preferred == "":
                preferred = value
            elif record.nameID == 17 and preferred_sub == "":
                preferred_sub = value

        # A font of a large family names itself twice: once to fit four styles
        # ("Avenir Black", "Regular") and once in full ("Avenir", "Black"). The
        # full family goes with the full style, or every weight is "Avenir"
        if preferred != "":
            family = preferred
            sub = preferred_sub if preferred_sub != "" else sub

        # The font as it stands, then each named instance of a variable font.
        # Instances are numbered from 1, in the order the font lists them; an
        # instance is named by the first readable record of its name, as the
        # family and subfamily are.
        styles = [(0, sub)]
        if "fvar" in ft_font:
            for instance, definition in enumerate(ft_font["fvar"].instances, start=1):
                for record in ft_font["name"].names:
                    if record.nameID != definition.subfamilyNameID:
                        continue
                    try:
                        styles.append((instance, record.toUnicode()))
                    except UnicodeDecodeError:
                        continue
                    break

        # "Oblique" is a synonym of "Italic"; "Book" is not "Regular"
        aspects = ["Regular", "Bold", "Italic", "Oblique"]
        fonts: list[SystemFont] = []
        for instance, subfamily in styles:
            labels = subfamily.split()
            matches = {aspect for aspect in aspects if aspect in labels}

            if "Bold" in matches:
                labels = [
                    label
                    for label in labels
                    if label not in ("Bold", "Italic", "Oblique")
                ]
                if "Italic" in matches or "Oblique" in matches:
                    aspect = FontStyle.BOLDITALIC
                else:
                    aspect = FontStyle.BOLD
            elif "Italic" in matches or "Oblique" in matches:
                labels = [
                    label for label in labels if label not in ("Italic", "Oblique")
                ]
                aspect = FontStyle.ITALIC
            else:
                labels = [] if "Regular" in matches else labels
                aspect = FontStyle.REGULAR

            subfamily = " ".join(labels)
            font_name = " ".join([family, subfamily]) if subfamily != "" else family
            font_name = font_name.strip()
            if not font_name:
                continue

            # some single line fonts are known by name
            font = SystemFont(font_name, font_name.lower().startswith("olf "))
            # the font of a collection in the low 16 bits, the instance above
            font.set_path(aspect, path, face_index | (instance << 16))
            fonts.append(font)

        return fonts


def _name_of(ft_font: TTFont, name_id: int) -> str:
    """A name of a font, preferring the English record as FreeType does"""
    name = ft_font["name"].getDebugName(name_id)
    return name or ""


def _system_font_faces(
    ft_font: TTFont, path: str, face_index: int = 0
) -> list[SystemFont]:
    """The faces of one font of a file, named as FreeType names them (the
    typographic family and style, else the family and subfamily) with the
    words of the four styles taken out of the style name"""
    family = _name_of(ft_font, 16) or _name_of(ft_font, 1)
    style_name = _name_of(ft_font, 17) or _name_of(ft_font, 2)
    if not family:
        return []
    if "OS/2" in ft_font and ft_font["OS/2"].version != 0xFFFF:
        selection = ft_font["OS/2"].fsSelection
        italic = bool(selection & (1 | 512))
        bold = bool(selection & 32)
    else:
        mac_style = ft_font["head"].macStyle
        italic, bold = bool(mac_style & 2), bool(mac_style & 1)

    def remove(text: str, word: str) -> tuple[str, bool]:
        found = text.find(word)
        if found == -1:
            return text, False
        return text[:found] + text[found + len(word) :], True

    style = style_name
    if italic:
        style, removed = remove(style, "Italic")
        if not removed:
            style, _ = remove(style, "Oblique")
    if bold:
        style, _ = remove(style, "Bold")
    aspect = {
        (False, False): FontStyle.REGULAR,
        (True, False): FontStyle.BOLD,
        (False, True): FontStyle.ITALIC,
        (True, True): FontStyle.BOLDITALIC,
    }[(bold, italic)]
    style, removed = remove(style, "Regular")
    if not removed:
        style, _ = remove(style, "Book")
    style = " ".join(style.split())
    font_name = f"{family} {style}" if style else family

    font = SystemFont(font_name, font_name.lower().startswith("olf "))
    font.set_path(aspect, path, face_index)
    faces = [font]
    if "fvar" in ft_font:
        # each named instance of a variable font is a face of its own
        for instance, definition in enumerate(ft_font["fvar"].instances, start=1):
            name = _name_of(ft_font, definition.subfamilyNameID)
            instance_name = " ".join(
                w for w in name.split() if w not in ("Regular", "Book")
            )
            instance_font = SystemFont(
                f"{family} {instance_name}" if instance_name else family
            )
            instance_font.set_path(aspect, path, face_index | (instance << 16))
            faces.append(instance_font)
    return faces


def available_fonts() -> list[FontInfo]:
    """Get available fonts without initializing the font manager on import."""
    return FontManager().available_fonts()


# ---- glyph outlines ----

# A font is read at this many pixels to the em: a glyph's points are kept to
# 1/64 of a pixel, as FreeType keeps them, and OpenCASCADE reads text at this
# size to make shapes of it.
PIXELS_PER_EM = 4800


def _div_fix(a: int, b: int) -> int:
    """FreeType's 16.16 fixed point division, rounded"""
    sign = -1 if (a < 0) != (b < 0) else 1
    a, b = abs(a), abs(b)
    return sign * ((a * 65536 + b // 2) // b)


def _mul_fix(a: float, b: int) -> int:
    """FreeType's 16.16 fixed point product, rounded half away from zero"""
    product = a * b
    return int(math.copysign(math.floor(abs(product) / 65536 + 0.5), product))


@dataclass(frozen=True)
class GlyphSegment:
    """One edge of a glyph: a ``"line"`` between two points, or a
    ``"bezier"`` curve on its poles (three for a quadratic, four for a
    cubic), in pixels from the glyph's origin."""

    kind: str
    points: tuple[tuple[float, float], ...]


class FontFace:
    """One face of a font file, read for drawing text.

    Outlines are read unhinted at ``PIXELS_PER_EM`` and rounded to 1/64 of a
    pixel, as FreeType reads them. All lengths are in pixels.

    Args:
        path (str): the font file
        face_index (int, optional): the font within a collection, and the
            named instance of a variable font above the low 16 bits.
            Defaults to 0.
        slant (bool, optional): slant upright glyphs by 10 degrees to make an
            italic. Defaults to False.
        single_stroke (bool, optional): the font draws open strokes.
            Defaults to False.
    """

    _cache: dict[tuple[str, int, bool, bool], FontFace] = {}

    def __init__(
        self,
        path: str,
        face_index: int = 0,
        slant: bool = False,
        single_stroke: bool = False,
    ):
        self.path = path
        self.single_stroke = single_stroke
        index, instance = face_index & 0xFFFF, face_index >> 16
        self.font = TTFont(path, fontNumber=index, lazy=True)
        location = None
        if instance and "fvar" in self.font:
            instances = self.font["fvar"].instances
            if instance <= len(instances):
                location = dict(instances[instance - 1].coordinates)
        self.glyphs = self.font.getGlyphSet(location=location)
        self.glyph_order = self.font.getGlyphOrder()
        self.cmap = self.font.getBestCmap() or {}
        self.units_per_em = self.font["head"].unitsPerEm
        self.x_scale = _div_fix(PIXELS_PER_EM * 64, self.units_per_em)

        # the shear of a slanted italic, as a 16.16 matrix
        self.matrix: tuple[int, int, int, int] | None = None
        if slant:
            angle = math.radians(10.0)
            xx = int(math.cos(-angle) * 65536)
            xy = _mul_fix(int(math.tan(angle) * 65536), xx)
            self.matrix = (xx, xy, 0, xx)

        # vertical metrics as FreeType reports them
        hhea = self.font["hhea"]
        ascender, descender = hhea.ascent, hhea.descent
        height = ascender - descender + hhea.lineGap
        if not (ascender or descender) and "OS/2" in self.font:
            os2 = self.font["OS/2"]
            if os2.sTypoAscender or os2.sTypoDescender:
                ascender, descender = os2.sTypoAscender, os2.sTypoDescender
                height = ascender - descender + os2.sTypoLineGap
            else:
                ascender, descender = os2.usWinAscent, -os2.usWinDescent
                height = ascender - descender
        scale = PIXELS_PER_EM / self.units_per_em
        self.ascender = ascender * scale
        self.descender = descender * scale
        self.line_spacing = height * scale

        self.kerning = self._kerning_pairs()
        self._outlines: dict[str, list[list[GlyphSegment]]] = {}

    @classmethod
    def open(
        cls,
        path: str,
        face_index: int = 0,
        slant: bool = False,
        single_stroke: bool = False,
    ) -> FontFace:
        """The face of a font file, read once per process"""
        key = (os.path.abspath(path), face_index, slant, single_stroke)
        face = cls._cache.get(key)
        if face is None:
            face = cls(path, face_index, slant, single_stroke)
            cls._cache[key] = face
        return face

    def _kerning_pairs(self) -> dict[tuple[str, str], int]:
        """The pairs of the font's 'kern' table: its horizontal format 0
        subtables, added together unless one overrides"""
        pairs: dict[tuple[str, str], int] = {}
        if "kern" not in self.font:
            return pairs
        try:
            tables = self.font["kern"].kernTables
        except Exception:  # pylint: disable=broad-except
            return pairs
        for table in tables:
            if getattr(table, "version", 0) != 0 or getattr(table, "format", 0) != 0:
                continue
            coverage = getattr(table, "coverage", 1)
            if coverage & ~8 != 1:
                continue
            for pair, value in table.kernTable.items():
                if coverage & 8:
                    pairs[pair] = value
                else:
                    pairs[pair] = pairs.get(pair, 0) + value
        return pairs

    def glyph_name(self, char: str) -> str:
        """The glyph drawn for a character: the font's missing glyph when it
        has none"""
        return self.cmap.get(ord(char), self.glyph_order[0])

    def _transformed(self, x: int, y: int) -> tuple[int, int]:
        if self.matrix is None:
            return x, y
        xx, xy, yx, yy = self.matrix
        return (_mul_fix(x, xx) + _mul_fix(y, xy), _mul_fix(x, yx) + _mul_fix(y, yy))

    def advance(self, char: str, next_char: str | None) -> float:
        """How far the pen moves past ``char`` when ``next_char`` follows"""
        name = self.glyph_name(char)
        advance = _mul_fix(self.glyphs[name].width, self.x_scale)
        advance = self._transformed(advance, 0)[0]
        kern = 0
        if next_char and self.kerning and ord(char) in self.cmap:
            if ord(next_char) in self.cmap:
                units = self.kerning.get((name, self.cmap[ord(next_char)]), 0)
                kern = _mul_fix(units, self.x_scale)
        return (advance + kern) / 64.0

    def outline(self, char: str) -> list[list[GlyphSegment]]:
        """The contours of a character's glyph, each a list of segments.

        The edges are those OpenCASCADE makes of the outline: a line between
        neighbouring on-curve points, a quadratic Bézier for each off-curve
        point of a TrueType contour (with the on-curve points between two of
        them implied), a cubic for each pair of a PostScript contour. A
        contour is closed with a line; a single stroke font's strokes are
        left open.
        """
        name = self.glyph_name(char)
        if name not in self._outlines:
            self._outlines[name] = self._read_outline(name)
        return self._outlines[name]

    def _contours(self, name: str) -> Iterator[tuple[list, list]]:
        """Each contour of a glyph as its points (in 1/64 pixel) and their
        kinds: "on", "conic" or "cubic" """
        pen = _PointCollector(self.glyphs)
        self.glyphs[name].drawPoints(pen)
        for contour in pen.contours:
            points: list[tuple[int, int]] = []
            tags: list[str] = []
            cubic = False
            for (x, y), segment_type in contour:
                points.append(
                    self._transformed(
                        _mul_fix(x, self.x_scale), _mul_fix(y, self.x_scale)
                    )
                )
                cubic = cubic or segment_type == "curve"
                tags.append("on" if segment_type is not None else "off")
            kind = "cubic" if cubic else "conic"
            yield points, [kind if t == "off" else t for t in tags]

    def _read_outline(self, name: str) -> list[list[GlyphSegment]]:
        # pylint: disable=too-many-locals, too-many-branches
        precision = 1e-7 * PIXELS_PER_EM  # 1e-7 in model units at size 1
        contours: list[list[GlyphSegment]] = []
        for raw_points, tags in self._contours(name):
            count = len(raw_points)
            if count == 0 or (count < 3 and not self.single_stroke):
                continue  # a closed contour needs three points
            points = [(x / 64.0, y / 64.0) for x, y in raw_points]
            segments: list[GlyphSegment] = []
            current = points[-1]
            following = points[0]
            is_line = not self.single_stroke and tags[-1] == "on"
            line_start = current
            for index in range(count):
                previous, current = current, following
                following = points[(index + 1) % count]
                tag = tags[index]
                if tag == "on":
                    if not is_line:
                        line_start, is_line = current, True
                        continue
                    if math.dist(current, line_start) > precision:
                        segments.append(GlyphSegment("line", (line_start, current)))
                    line_start = current
                elif tag == "conic":
                    is_line = False
                    start, end = previous, following
                    if tags[(index - 1) % count] == "conic":
                        start = _midpoint(current, previous)
                    if tags[(index + 1) % count] == "conic":
                        end = _midpoint(current, following)
                    segments.append(GlyphSegment("bezier", (start, current, end)))
                elif tag == "cubic" and tags[(index + 1) % count] == "cubic":
                    is_line = False
                    last = points[(index + 2) % count]
                    segments.append(
                        GlyphSegment("bezier", (previous, current, following, last))
                    )
            if not segments:
                continue
            first, last = segments[0].points[0], segments[-1].points[-1]
            if not self.single_stroke and math.dist(first, last) > precision:
                segments.append(GlyphSegment("line", (last, first)))
            contours.append(segments)
        return contours


class _PointCollector(AbstractPointPen):
    """The contours of a glyph as lists of (point, segment type), with the
    glyphs it is composed of drawn in"""

    def __init__(self, glyphs):
        self.glyphs = glyphs
        self.contours: list[list[tuple[tuple[float, float], str | None]]] = []

    def beginPath(self, identifier=None, **kwargs):
        self.contours.append([])

    def endPath(self):
        pass

    def addPoint(  # pylint: disable=too-many-arguments, too-many-positional-arguments
        self, pt, segmentType=None, smooth=False, name=None, identifier=None, **kwargs
    ):
        self.contours[-1].append((pt, segmentType))

    def addComponent(self, baseGlyphName, transformation, identifier=None, **kwargs):
        self.glyphs[baseGlyphName].drawPoints(TransformPointPen(self, transformation))


def _midpoint(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)


# ---- layout ----

_COMMAND_CHARACTERS = "\r\a\f\b\v"
_TAB_SIZE = 8


def layout_text(
    face: FontFace,
    txt: str,
    text_align: tuple[TextAlign, TextAlign],
) -> list[tuple[str, tuple[float, float]]]:
    """Where each visible character of ``txt`` goes: its glyph's origin, in
    pixels.

    Lines are broken at newlines and each is aligned horizontally on x = 0
    (``TextAlign.LEFT``, ``CENTER`` or ``RIGHT``, by its advance width). The
    block of lines is aligned vertically on y = 0 by the top of the first
    line (``TOP``), its baseline (``TOPFIRSTLINE``), the middle of the lines
    (``CENTER``) or the baseline of the last (``BOTTOM``).
    """
    # pylint: disable=too-many-locals, too-many-branches
    symbols = [c for c in txt if c not in _COMMAND_CHARACTERS]
    if not symbols:
        return []

    corners: list[list[float]] = []
    pen_x = 0.0
    symbol_count = 0
    for index, char in enumerate(symbols):
        # OpenCASCADE kerns the last character with itself (the character
        # after it is taken to be the one before the end, which is itself)
        if index + 1 < len(symbols):
            next_char: str | None = symbols[index + 1]
        else:
            next_char = char if len(symbols) > 1 else None
        if char == "\n":
            symbol_count = 0
            advance = 0.0
        elif char == "\t":
            spaces = _TAB_SIZE - (symbol_count - 1) % _TAB_SIZE
            advance = face.advance(" ", next_char) * spaces
            symbol_count += spaces
        else:
            advance = face.advance(char, next_char)
        symbol_count += 1
        corners.append([pen_x, 0.0])
        pen_x += advance
    last_symbol_width = pen_x - corners[-1][0]

    horizontal, vertical = text_align
    lines = 0
    pen_line = -face.ascender
    line_start = 0

    def new_line(last: int):
        nonlocal lines, pen_line, line_start
        if line_start < len(corners):
            x_min = corners[line_start][0]
            if last + 1 < len(corners):
                x_max = corners[last + 1][0]
            else:
                x_max = corners[last][0] + last_symbol_width
            width = x_max - x_min
            if horizontal == TextAlign.RIGHT:
                move_x = -x_min - width
            elif horizontal == TextAlign.CENTER:
                move_x = -x_min - 0.5 * width
            else:
                move_x = -x_min
            for corner in corners[line_start : last + 1]:
                corner[0] += move_x
                corner[1] += pen_line
            line_start = last + 1
        lines += 1
        pen_line -= face.line_spacing

    for index, char in enumerate(symbols):
        if char == "\n":
            new_line(index)
    new_line(len(corners) - 1)

    if vertical == TextAlign.BOTTOM:
        top = -face.line_spacing - pen_line
    elif vertical == TextAlign.CENTER:
        top = 0.5 * face.line_spacing * lines
    elif vertical == TextAlign.TOPFIRSTLINE:
        top = face.ascender
    else:
        top = 0.0
    return [
        (char, (corner[0], corner[1] + top))
        for char, corner in zip(symbols, corners)
        if char not in "\n \t"
    ]
