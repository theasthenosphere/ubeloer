"""
UBELoER v4.0.0 Phase 2.16 -- ELF64 Writer
===========================================
What: Core ELF64 binary writer. Takes sections, symbols, and relocations,
      then emits a well-formed ELF64 binary (relocatable .o or executable).
Why:  This is the final stage of the emit pipeline -- it serializes all
      accumulated sections into a byte stream that readelf can parse and
      (for executables) the Linux kernel can load and execute.

Layout (executable):
    [Elf64Ehdr]                     -- 64 bytes
    [Elf64Phdr * n]                 -- 56 bytes each
    [section data, padded to alignment]
    [Elf64Shdr * m]                 -- 64 bytes each

Layout (relocatable .o):
    [Elf64Ehdr]                     -- 64 bytes
    [section data, padded to alignment]
    [Elf64Shdr * m]                 -- 64 bytes each

Interface contract:
    - Pass 2.17 (x86-64 encoder): provides pre-encoded machine code bytes
      via add_section() with a .text ElfSection. The writer does NOT encode
      instructions -- it accepts raw bytes.
    - Pass 2.18 (linker): consumes the .o output. Must resolve:
        R_X86_64_64   -- patch 8 bytes at offset with S + A
        R_X86_64_PC32 -- patch 4 bytes at offset with S + A - P
        R_X86_64_PLT32 -- patch 4 bytes at offset with L + A - P
      where S = symbol value, A = addend, P = relocation offset, L = PLT entry.

Owns: ElfWriter
Depends on: __future__, typing, struct
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from .elf_types import (
    ELF_IDENT,
    Elf64Ehdr, Elf64Phdr, Elf64Shdr, Elf64Sym, Elf64Rela,
    ET_REL, ET_EXEC,
    EM_X86_64, EV_CURRENT,
    SHT_NULL, SHT_PROGBITS, SHT_SYMTAB, SHT_STRTAB, SHT_RELA, SHT_NOBITS,
    SHF_ALLOC, SHF_EXECINSTR, SHF_WRITE,
    PT_LOAD,
    PF_R, PF_W, PF_X,
    SHN_UNDEF,
    elf64_st_info, elf64_r_info,
    STB_LOCAL, STT_NOTYPE, STT_SECTION, STV_DEFAULT,
)
from .section_builder import (
    ElfSection, StringTable,
    make_null_section, make_shstrtab_section, make_strtab_section,
    make_symtab_section, make_rela_section, make_note_ubmeta_section,
)


# =============================================================================
# SECTION 1 -- Internal Symbol Record
# =============================================================================

class _SymbolRecord:
    """
    What: Internal bookkeeping for a symbol before final packing.
    Why:  Symbols are added incrementally; their final strtab offsets and
          section indices are resolved during build().
    """
    __slots__ = ('name', 'section_idx', 'offset', 'size', 'binding', 'type_')

    def __init__(
        self,
        name: str,
        section_idx: int,
        offset: int,
        size: int,
        binding: int,
        type_: int,
    ) -> None:
        self.name = name
        self.section_idx = section_idx
        self.offset = offset
        self.size = size
        self.binding = binding
        self.type_ = type_


# =============================================================================
# SECTION 2 -- Internal Relocation Record
# =============================================================================

class _RelocationRecord:
    """
    What: Internal bookkeeping for a relocation entry before final packing.
    Why:  Relocations reference sections and symbols by index; these are
          resolved during build().
    """
    __slots__ = ('section_idx', 'offset', 'sym_idx', 'type_', 'addend')

    def __init__(
        self,
        section_idx: int,
        offset: int,
        sym_idx: int,
        type_: int,
        addend: int,
    ) -> None:
        self.section_idx = section_idx
        self.offset = offset
        self.sym_idx = sym_idx
        self.type_ = type_
        self.addend = addend


# =============================================================================
# SECTION 3 -- Default Virtual Address Base
# =============================================================================

# What: Default base virtual address for ET_EXEC executables on Linux x86-64.
# Why:  The kernel maps the first PT_LOAD segment here. This is the
#       traditional default used by ld and is above the kernel's reserved
#       low-address range.
DEFAULT_EXEC_BASE = 0x400000

# What: Page size for alignment.
PAGE_SIZE = 0x1000


def _section_class(flags: int) -> int:
    """
    What: Protection class of a section: 0=RW, 1=RX, 2=RO, 3=NONALLOC.
    Why:  One PT_LOAD per class instead of a single PT_LOAD whose flags are
          OR'd across every section (which is why emitted binaries are R+W+E).
    NOTE: WRITE is tested BEFORE EXECINSTR deliberately. `.text` as built by
          crate_to_elf.ub carries SHF_ALLOC|SHF_EXECINSTR|SHF_WRITE (it holds
          the argv magic table the _start stub writes into), so it classifies
          RW and its segment still gets PF_X. That keeps the segment R+W+E for
          now; the separate follow-up that moves those writable bytes out of
          .text is what actually makes the split W^X-clean. Ordering the test
          the other way would put .text in RX and silently drop the WRITE the
          stub needs. Mirrors writer.ub::section_class.
    """
    if not (flags & SHF_ALLOC):
        return 3
    if flags & SHF_WRITE:
        return 0
    if flags & SHF_EXECINSTR:
        return 1
    return 2


# =============================================================================
# SECTION 4 -- ElfWriter
# =============================================================================

class ElfWriter:
    """
    What: Accumulates ELF sections, symbols, and relocations, then builds
          a complete ELF64 binary.
    Why:  The write process is two-phase: (1) add content, (2) build binary.
          This separation allows crate_to_elf to populate sections from
          MicroopCrate data without knowing final layout.
    """

    def __init__(self) -> None:
        # What: User-added sections (not counting null, shstrtab, strtab, symtab, rela).
        self._sections: List[ElfSection] = []
        # What: Symbols to be packed into .symtab.
        self._symbols: List[_SymbolRecord] = []
        # What: Relocations to be packed into .rela.* sections.
        self._relocations: List[_RelocationRecord] = []
        # What: Entry point symbol offset (for ET_EXEC).
        self._entry_offset: int = 0

    # -----------------------------------------------------------------
    # Public API: content accumulation
    # -----------------------------------------------------------------

    def add_section(self, section: ElfSection) -> int:
        """
        What: Add a section and return its user-section index (0-based into
              self._sections). The final section-header index in the ELF will
              differ because of inserted null/shstrtab/strtab/symtab/rela
              sections.
        Why:  Callers need the index to reference sections in add_symbol and
              add_relocation.
        """
        idx = len(self._sections)
        self._sections.append(section)
        return idx

    def add_ubmeta_note(
        self,
        abi_major: int = 1,
        abi_minor: int = 0,
        min_kernel: int = 23,
        flags: int = 0,
    ) -> int:
        """Add ABI_V1 §5 .note.ubmeta; identical payload in both twins."""
        return self.add_section(
            make_note_ubmeta_section(abi_major, abi_minor, min_kernel, flags)
        )

    def add_symbol(
        self,
        name: str,
        section_idx: int,
        offset: int,
        size: int,
        binding: int,
        type_: int,
    ) -> int:
        """
        What: Register a symbol and return its index in the symbol list.
        Why:  Relocations reference symbols by index. The caller stores the
              returned index for add_relocation().

        Args:
            name        -- Symbol name (interned into .strtab).
            section_idx -- User-section index from add_section() (or -1 for SHN_UNDEF).
            offset      -- Offset within the section (st_value for relocatables).
            size        -- Symbol size in bytes (0 if unknown).
            binding     -- STB_LOCAL or STB_GLOBAL.
            type_       -- STT_FUNC, STT_OBJECT, STT_NOTYPE.
        """
        idx = len(self._symbols)
        self._symbols.append(_SymbolRecord(
            name=name,
            section_idx=section_idx,
            offset=offset,
            size=size,
            binding=binding,
            type_=type_,
        ))
        return idx

    def add_relocation(
        self,
        section_idx: int,
        offset: int,
        sym_idx: int,
        type_: int,
        addend: int,
    ) -> None:
        """
        What: Register a relocation entry.
        Why:  Marks a position in section_idx's data that the linker must patch.

        Args:
            section_idx -- User-section index (from add_section()) that the
                          relocation applies to.
            offset      -- Byte offset within that section.
            sym_idx     -- Symbol index (from add_symbol()) being referenced.
            type_       -- R_X86_64_64, R_X86_64_PC32, or R_X86_64_PLT32.
            addend      -- Constant addend.
        """
        self._relocations.append(_RelocationRecord(
            section_idx=section_idx,
            offset=offset,
            sym_idx=sym_idx,
            type_=type_,
            addend=addend,
        ))

    def set_entry_point(self, offset: int) -> None:
        """
        What: Set the entry point offset for ET_EXEC binaries.
        Why:  The kernel jumps to e_entry when loading an executable. This is
              typically the offset of _start or main within .text.

        Args:
            offset -- Byte offset within the .text section.
        """
        self._entry_offset = offset

    # -----------------------------------------------------------------
    # Public API: build final binary
    # -----------------------------------------------------------------

    def build_relocatable(self) -> bytes:
        """
        What: Emit an ET_REL (.o) file. Section headers only, no program headers.
        Why:  Produces a linker-consumable object file. Pass 2.18 combines these.
        """
        return self._build(elf_type=ET_REL)

    def build_executable(self) -> bytes:
        """
        What: Emit an ET_EXEC binary with program headers for direct execution.
        Why:  Produces a standalone Linux x86-64 executable. The kernel loads
              PT_LOAD segments and jumps to e_entry.
        """
        return self._build(elf_type=ET_EXEC)

    # -----------------------------------------------------------------
    # Internal: layout and serialization
    # -----------------------------------------------------------------

    def _build(self, elf_type: int) -> bytes:
        """
        What: Core build routine for both ET_REL and ET_EXEC.
        Why:  The layout algorithm is:
              1. Build string tables (shstrtab, strtab)
              2. Build symtab
              3. Build rela sections
              4. Assign section header indices
              5. Compute file offsets (with alignment padding)
              6. For ET_EXEC: compute virtual addresses and program headers
              7. Pack everything into a byte stream
        """
        # -- Step 1: Determine final section ordering --
        # What: The canonical order is:
        #   [0] null, [1..N] user sections, [N+1] .symtab, [N+2] .strtab,
        #   [N+3..] .rela.* sections, [last] .shstrtab
        # Why: This order ensures .strtab and .symtab indices are known
        #      before .rela sections reference them.

        # What: Map from user section index to final section-header index.
        # Why:  User sections are 0-based; final indices start at 1 (after null).
        user_to_final: dict[int, int] = {}
        for i in range(len(self._sections)):
            user_to_final[i] = i + 1  # What: +1 for null section at index 0

        n_user = len(self._sections)

        # What: Reserve indices for generated sections.
        symtab_shndx = n_user + 1
        strtab_shndx = n_user + 2

        # What: Group relocations by target section.
        rela_by_section: dict[int, List[_RelocationRecord]] = {}
        for rel in self._relocations:
            rela_by_section.setdefault(rel.section_idx, []).append(rel)

        # What: Assign rela section indices.
        rela_shndx_map: dict[int, int] = {}  # user_section_idx -> rela section final index
        next_idx = strtab_shndx + 1
        for user_idx in sorted(rela_by_section.keys()):
            rela_shndx_map[user_idx] = next_idx
            next_idx += 1

        shstrtab_shndx = next_idx
        total_sections = shstrtab_shndx + 1

        # -- Step 2: Build string tables --
        strtab = StringTable()
        shstrtab = StringTable()

        # What: Intern all section names into shstrtab.
        shstrtab.add("")  # What: Null section name
        for sec in self._sections:
            shstrtab.add(sec.name)
        shstrtab.add(".symtab")
        shstrtab.add(".strtab")
        for user_idx in sorted(rela_by_section.keys()):
            target_name = self._sections[user_idx].name
            rela_name = f".rela{target_name}"
            shstrtab.add(rela_name)
        shstrtab.add(".shstrtab")

        # What: Intern all symbol names into strtab.
        strtab.add("")  # What: Null symbol name
        for sym in self._symbols:
            strtab.add(sym.name)

        # -- Step 3: Sort symbols (locals first, then globals) --
        # Why:  ELF spec requires all STB_LOCAL symbols before STB_GLOBAL in .symtab.
        #       sh_info = index of first global symbol.
        local_syms = [s for s in self._symbols if s.binding == STB_LOCAL]
        global_syms = [s for s in self._symbols if s.binding != STB_LOCAL]

        # What: Build old-index to new-index mapping for relocation fixup.
        ordered_syms = local_syms + global_syms
        old_to_new_sym: dict[int, int] = {}
        for old_idx, sym in enumerate(self._symbols):
            new_idx = ordered_syms.index(sym)
            # What: +1 because symtab entry 0 is the null symbol.
            old_to_new_sym[old_idx] = new_idx + 1

        # What: First global symbol index (1-based, accounting for null entry).
        first_global = len(local_syms) + 1

        # -- Step 4: Pack symtab --
        symtab_data = bytearray()
        # What: Null symbol entry (index 0).
        symtab_data.extend(Elf64Sym().pack())
        for sym in ordered_syms:
            final_shndx = user_to_final[sym.section_idx] if sym.section_idx >= 0 else SHN_UNDEF
            entry = Elf64Sym(
                st_name=strtab.offset_of(sym.name),
                st_info=elf64_st_info(sym.binding, sym.type_),
                st_other=STV_DEFAULT,
                st_shndx=final_shndx,
                st_value=sym.offset,
                st_size=sym.size,
            )
            symtab_data.extend(entry.pack())

        # -- Step 5: Pack rela sections --
        rela_sections_data: dict[int, bytes] = {}  # user_section_idx -> packed rela data
        for user_idx in sorted(rela_by_section.keys()):
            rela_data = bytearray()
            for rel in rela_by_section[user_idx]:
                new_sym_idx = old_to_new_sym[rel.sym_idx]
                entry = Elf64Rela(
                    r_offset=rel.offset,
                    r_info=elf64_r_info(new_sym_idx, rel.type_),
                    r_addend=rel.addend,
                )
                rela_data.extend(entry.pack())
            rela_sections_data[user_idx] = bytes(rela_data)

        # -- Step 6: Compute file offsets --
        # What: File layout is ELF header, then (for exec) program headers,
        #       then section data, then section headers.

        is_exec = (elf_type == ET_EXEC)

        # What: Count program headers for executable layout.
        if is_exec:
            # What: One PT_LOAD per distinct permission set.
            # Why:  Simplified: we use one PT_LOAD for text (R+X) and one
            #       for data (R+W). If no data sections, just one.
            n_phdr = self._count_load_segments()
        else:
            n_phdr = 0

        # What: Offset after ELF header + program headers.
        data_start = Elf64Ehdr.SIZE + (n_phdr * Elf64Phdr.SIZE)

        # What: Build the ordered list of all sections with their data.
        all_sections: List[Tuple[ElfSection, bytes, int]] = []
        # Format: (section_template, data_bytes, final_shndx)

        # [0] Null section
        null_sec = make_null_section()
        all_sections.append((null_sec, b"", 0))

        # [1..N] User sections
        for i, sec in enumerate(self._sections):
            all_sections.append((sec, sec.data, user_to_final[i]))

        # [N+1] .symtab
        symtab_sec = ElfSection(
            name=".symtab",
            type_=SHT_SYMTAB,
            flags=0,
            data=bytes(symtab_data),
            addralign=8,
            entsize=Elf64Sym.SIZE,
            link=strtab_shndx,
            info=first_global,
        )
        all_sections.append((symtab_sec, symtab_sec.data, symtab_shndx))

        # [N+2] .strtab
        strtab_sec = ElfSection(
            name=".strtab",
            type_=SHT_STRTAB,
            flags=0,
            data=strtab.data(),
            addralign=1,
        )
        all_sections.append((strtab_sec, strtab_sec.data, strtab_shndx))

        # [N+3..] .rela.* sections
        for user_idx in sorted(rela_by_section.keys()):
            target_name = self._sections[user_idx].name
            rela_name = f".rela{target_name}"
            rela_sec = ElfSection(
                name=rela_name,
                type_=SHT_RELA,
                flags=0,
                data=rela_sections_data[user_idx],
                addralign=8,
                entsize=Elf64Rela.SIZE,
                link=symtab_shndx,
                info=user_to_final[user_idx],
            )
            all_sections.append((rela_sec, rela_sec.data, rela_shndx_map[user_idx]))

        # [last] .shstrtab
        shstrtab_sec = ElfSection(
            name=".shstrtab",
            type_=SHT_STRTAB,
            flags=0,
            data=shstrtab.data(),
            addralign=1,
        )
        all_sections.append((shstrtab_sec, shstrtab_sec.data, shstrtab_shndx))

        assert len(all_sections) == total_sections, (
            f"Expected {total_sections} sections, got {len(all_sections)}"
        )

        # -- File layout: partition loadable sections by protection class ----
        # Why:  A single PT_LOAD covering everything must OR together every
        #       section's flags, so it comes out R+W+E. Assigning offsets class
        #       by class, page-aligned, lets each class get its own PT_LOAD
        #       carrying only the permissions it needs.
        # Order: PROLOGUE (ehdr+phdrs) -> RW -> RX -> RO -> NONALLOC. With
        #       n_phdr pinned at the constant 4, data_start is always
        #       64 + 4*56 = 0x120, so the RW class ALWAYS begins at file 0x1000
        #       / vaddr 0x401000 regardless of how big .text or .rodata get.
        # Vaddrs stay an IDENTITY map (p_vaddr = DEFAULT_EXEC_BASE + p_offset),
        #       so _vaddr_for_offset stays correct and the
        #       vaddr === offset (mod PAGE_SIZE) congruence holds by
        #       CONSTRUCTION rather than by check.
        # !! offsets are NO LONGER monotonic in section index. The emission loop
        #    below pads FORWARD ONLY, so it MUST walk emit_order (ascending file
        #    offset), never the section index -- see the note there.
        # ET_REL keeps the old behaviour byte-for-byte: class is forced to 0 for
        #    every section, the null section participates, and no page alignment
        #    is applied, so class 0 degenerates to the original in-index-order
        #    pass. Object files have no segments to protect.
        emit_order: List[int] = []     # section indices, ascending file offset
        emit_offs: List[int] = []      # parallel file offsets
        seg_starts: List[int] = []
        seg_ends: List[int] = []
        seg_memends: List[int] = []
        seg_flagsv: List[int] = []
        seg_anyv: List[bool] = []

        current_offset = data_start
        si_start = 1 if is_exec else 0
        for cls in range(4):
            # What: page-align the start of each ALLOC class (not NONALLOC).
            if is_exec and cls < 3 and current_offset % PAGE_SIZE != 0:
                current_offset += PAGE_SIZE - (current_offset % PAGE_SIZE)
            seg_start = current_offset
            # ENFORCE the constant the extern-static ABI is pinned to. cls 0 is the
            # RW class; on the exec path it MUST begin at file 0x1000, which under
            # the identity vaddr map is 0x401000.
            #
            # Three things silently depend on this and none would fail loudly if it
            # drifted: mir/lower's magic_extern_static_addr hardcodes 0x401000 + 8i
            # for the seven ABI names; crate_to_elf's _start stub hardcodes three
            # movabs immediates writing argc/argv/envp to 0x401000/8/16; and .data
            # being FIRST in class RW is what puts the ABI block at the class
            # origin. Reorder the sections, add a second RW section ahead of .data,
            # or change n_phdr, and the stub writes argc somewhere else while every
            # reader still loads 0x401000 -- argc reads back garbage, silently, in
            # every emitted binary.
            if is_exec and cls == 0:
                assert seg_start == 0x1000, (
                    "RW class must start at file 0x1000 (extern-static ABI is "
                    f"pinned to 0x401000), got {seg_start:#x}")
            seg_memend = current_offset
            seg_flags = PF_R
            seg_any = False
            for si in range(si_start, len(all_sections)):
                sec, data, _ = all_sections[si]
                sec_cls = _section_class(sec.flags) if is_exec else 0
                if sec_cls != cls:
                    continue
                align = max(sec.addralign, 1)
                if current_offset % align != 0:
                    current_offset += align - (current_offset % align)
                emit_order.append(si)
                emit_offs.append(current_offset)
                seg_any = True
                if sec.flags & SHF_WRITE:
                    seg_flags |= PF_W
                if sec.flags & SHF_EXECINSTR:
                    seg_flags |= PF_X
                # What: NOBITS sections occupy no file space, only memory.
                if sec.type_ == SHT_NOBITS:
                    seg_memend = max(
                        seg_memend,
                        current_offset + getattr(sec, '_bss_size', 0),
                    )
                else:
                    current_offset += len(data)
            seg_end = current_offset
            seg_memend = max(seg_memend, seg_end)
            # Why: the next class must start past this one's MEMORY end, not
            #      just its file end, or a NOBITS tail would zero-fill over the
            #      next segment's vaddrs (identity map => mem overlap iff
            #      offset overlap).
            # EXEC ONLY. ET_REL has NO PT_LOAD segments, so there is no memory
            # overlap to prevent -- and charging a NOBITS section's memory size
            # to the FILE cursor there is simply wrong: a NOBITS section occupies
            # ZERO file bytes by definition. Unguarded, this grew every
            # relocatable object by exactly bss_size (measured: 512 -> 640 for a
            # 128-byte .bss) as dead padding before the section-header table --
            # on the LIVE canon bootstrap path (builder.py build_relocatable),
            # so every bootstrap object carried it. Mirrors writer.ub.
            if is_exec:
                current_offset = seg_memend
            if cls < 3:
                seg_starts.append(seg_start)
                seg_ends.append(seg_end)
                seg_memends.append(seg_memend)
                seg_flagsv.append(seg_flags)
                seg_anyv.append(seg_any)

        # What: re-key the class-ordered offsets back onto section INDEX,
        #       because every consumer below (shdrs, e_entry, symtab fixup)
        #       looks up offsets[section_index]. Index 0 (SHT_NULL) is absent
        #       from emit_order on the exec path and falls through to 0.
        offsets: List[int] = [0] * len(all_sections)
        for k, si in enumerate(emit_order):
            offsets[si] = emit_offs[k]

        # What: Section header table follows all section data.
        sh_table_offset = current_offset
        # What: Align to 8 bytes.
        if sh_table_offset % 8 != 0:
            sh_table_offset += 8 - (sh_table_offset % 8)

        # -- Step 7: For ET_EXEC, compute virtual addresses + program headers --
        phdrs: List[Elf64Phdr] = []
        if is_exec:
            phdrs = self._build_program_headers(
                seg_starts, seg_ends, seg_memends, seg_flagsv, seg_anyv,
                data_start, n_phdr,
            )

        # -- Step 8: Build section headers --
        shdrs: List[bytes] = []
        for idx, (sec, data, _) in enumerate(all_sections):
            sh_size = len(data)
            if sec.type_ == SHT_NOBITS:
                sh_size = getattr(sec, '_bss_size', 0)

            # What: Compute virtual address for loaded sections in executable.
            sh_addr = 0
            if is_exec and (sec.flags & SHF_ALLOC):
                sh_addr = self._vaddr_for_offset(offsets[idx], phdrs)

            shdr = Elf64Shdr(
                sh_name=shstrtab.offset_of(sec.name),
                sh_type=sec.type_,
                sh_flags=sec.flags,
                sh_addr=sh_addr,
                sh_offset=offsets[idx],
                sh_size=sh_size,
                sh_link=sec.link,
                sh_info=sec.info,
                sh_addralign=sec.addralign,
                sh_entsize=sec.entsize,
            )
            shdrs.append(shdr.pack())

        # -- Step 9: Compute entry point --
        entry_vaddr = 0
        if is_exec:
            # What: Entry is base + offset of first .text byte + user entry offset.
            for idx, (sec, data, _) in enumerate(all_sections):
                if sec.name == ".text" and (sec.flags & SHF_EXECINSTR):
                    entry_vaddr = self._vaddr_for_offset(offsets[idx], phdrs)
                    entry_vaddr += self._entry_offset
                    break

        # -- Step 10: Build ELF header --
        ehdr = Elf64Ehdr(
            e_ident=ELF_IDENT,
            e_type=elf_type,
            e_machine=EM_X86_64,
            e_version=EV_CURRENT,
            e_entry=entry_vaddr,
            e_phoff=Elf64Ehdr.SIZE if n_phdr > 0 else 0,
            e_shoff=sh_table_offset,
            e_flags=0,
            e_ehsize=Elf64Ehdr.SIZE,
            e_phentsize=Elf64Phdr.SIZE if n_phdr > 0 else 0,
            e_phnum=n_phdr,
            e_shentsize=Elf64Shdr.SIZE,
            e_shnum=total_sections,
            e_shstrndx=shstrtab_shndx,
        )

        # -- Step 11: Assemble the final binary --
        output = bytearray()

        # What: ELF header.
        output.extend(ehdr.pack())

        # What: Program headers (only for executables).
        for phdr in phdrs:
            output.extend(phdr.pack())

        # What: Section data with alignment padding.
        # !! Walk emit_order (ASCENDING FILE OFFSET), never the section index.
        #    This loop pads FORWARD ONLY -- it cannot move the cursor backwards
        #    -- so if it walked by index while offsets are assigned by
        #    protection class, the pad would be skipped and section data
        #    appended wherever the cursor happened to be, while sh_offset /
        #    p_offset / e_entry all still advertised the intended offset.
        #    Silently wrong, not a crash. The assert makes it loud instead.
        for k, idx in enumerate(emit_order):
            sec, data, _ = all_sections[idx]
            target_offset = emit_offs[k]
            assert len(output) <= target_offset, (
                "ELF emission cursor %d past section %d target offset %d "
                "(offsets not ascending)" % (len(output), idx, target_offset)
            )
            # What: Pad to reach this section's file offset.
            if len(output) < target_offset:
                output.extend(b'\x00' * (target_offset - len(output)))
            # What: Write section data (nothing for NOBITS).
            if sec.type_ != SHT_NOBITS:
                output.extend(data)

        # What: Pad to section header table offset.
        if len(output) < sh_table_offset:
            output.extend(b'\x00' * (sh_table_offset - len(output)))

        # What: Section header table.
        for shdr_bytes in shdrs:
            output.extend(shdr_bytes)

        # -- Step 12: For ET_EXEC, fix up symbol values to virtual addresses --
        # Why:  In relocatable files, st_value is the section offset.
        #       In executables, st_value must be the virtual address.
        if is_exec:
            output = self._fixup_symtab_for_exec(
                output, all_sections, offsets, phdrs,
                symtab_shndx, offsets[symtab_shndx] if symtab_shndx < len(offsets) else 0,
                ordered_syms, user_to_final,
                strtab,
            )

        return bytes(output)

    def _count_load_segments(self) -> int:
        """
        What: Program-header count for ET_EXEC. FIXED at 4, never derived from
              which sections happen to be present.
        Why:  data_start = 64 + n_phdr*56, and every class offset is measured
              from data_start. If n_phdr varied with the section mix, so would
              data_start, and so would the address of the argv magic table --
              which mir/lower.ub::magic_extern_static_addr and the movabs
              immediates in crate_to_elf.ub hard-code. Pinning it at 4 makes
              64 + 4*56 = 288 = 0x120 < 0x1000, so the first class always lands
              at file 0x1000 / vaddr 0x401000 for ANY program. The constant is
              PROLOGUE + RW + RX + RO; classes with no sections are emitted as
              PT_NULL padding rather than shrinking the table.
        """
        return 4

    def _build_program_headers(
        self,
        seg_starts: List[int],
        seg_ends: List[int],
        seg_memends: List[int],
        seg_flagsv: List[int],
        seg_anyv: List[bool],
        data_start: int,
        n_phdr: int,
    ) -> List[Elf64Phdr]:
        """
        What: One PT_LOAD per non-empty protection class, in ascending file
              offset: PROLOGUE, then RW, RX, RO as laid out in _build.
        Why:  The previous version emitted a SINGLE PT_LOAD spanning offset 0
              to the last ALLOC section, with p_flags OR'd across every section
              -- so any binary containing both writable data and code came out
              R+W+E. The classes are already laid out page-aligned and
              disjoint; this just describes them honestly to the loader.
        Empty classes contribute no PT_LOAD, so the emitted PT_LOADs stay
              sorted by both p_offset and p_vaddr (ELF requires ascending
              p_vaddr), and the table is padded to the constant n_phdr with
              PT_NULL.
        """
        from .elf_types import PT_NULL

        # PROLOGUE: the ELF header plus the program-header table itself. Mapped
        # read-only -- it must be resident but nothing writes or executes it.
        phdrs = [Elf64Phdr(
            p_type=PT_LOAD,
            p_flags=PF_R,
            p_offset=0,
            p_vaddr=DEFAULT_EXEC_BASE,
            p_paddr=DEFAULT_EXEC_BASE,
            p_filesz=data_start,
            p_memsz=data_start,
            p_align=PAGE_SIZE,
        )]

        for c in range(len(seg_anyv)):
            if not seg_anyv[c]:
                continue
            s_off = seg_starts[c]
            # IDENTITY vaddr map: p_vaddr = DEFAULT_EXEC_BASE + p_offset. This
            # makes the vaddr === offset (mod PAGE_SIZE) congruence an
            # invariant of CONSTRUCTION, and keeps _vaddr_for_offset's
            # `DEFAULT_EXEC_BASE + file_offset` correct for every segment.
            phdrs.append(Elf64Phdr(
                p_type=PT_LOAD,
                p_flags=seg_flagsv[c],
                p_offset=s_off,
                p_vaddr=DEFAULT_EXEC_BASE + s_off,
                p_paddr=DEFAULT_EXEC_BASE + s_off,
                p_filesz=seg_ends[c] - s_off,
                p_memsz=seg_memends[c] - s_off,
                p_align=PAGE_SIZE,
            ))

        while len(phdrs) < n_phdr:
            # What: Pad to the constant n_phdr with PT_NULL.
            # Why:  spell every field out rather than relying on Elf64Phdr's
            #       defaults (p_flags defaults to PF_R and p_align to 0x1000),
            #       so these bytes match writer.ub's PT_NULL padding exactly.
            phdrs.append(Elf64Phdr(
                p_type=PT_NULL, p_flags=0, p_offset=0, p_vaddr=0, p_paddr=0,
                p_filesz=0, p_memsz=0, p_align=0,
            ))

        return phdrs

    def _vaddr_for_offset(self, file_offset: int, phdrs: List[Elf64Phdr]) -> int:
        """
        What: Convert a file offset to a virtual address using program headers.
        Why:  Each PT_LOAD maps [p_offset, p_offset+p_filesz) to [p_vaddr, p_vaddr+p_filesz).
        """
        for phdr in phdrs:
            if phdr.p_type != PT_LOAD:
                continue
            if phdr.p_offset <= file_offset < phdr.p_offset + max(phdr.p_filesz, phdr.p_memsz):
                return phdr.p_vaddr + (file_offset - phdr.p_offset)
        # What: Fallback -- should not happen for well-formed binaries.
        return DEFAULT_EXEC_BASE + file_offset

    def _fixup_symtab_for_exec(
        self,
        output: bytearray,
        all_sections: List[Tuple[ElfSection, bytes, int]],
        offsets: List[int],
        phdrs: List[Elf64Phdr],
        symtab_shndx: int,
        symtab_file_offset: int,
        ordered_syms: List[_SymbolRecord],
        user_to_final: dict[int, int],
        strtab: StringTable,
    ) -> bytearray:
        """
        What: Patch symtab entries with virtual addresses for ET_EXEC.
        Why:  In relocatable files, st_value is the section-relative offset.
              In executables, st_value must be the absolute virtual address.
        """
        import struct as _struct

        # What: Skip the null symbol entry (24 bytes at start of symtab).
        sym_offset = symtab_file_offset + Elf64Sym.SIZE

        for sym in ordered_syms:
            if sym.section_idx >= 0:
                sec_file_offset = offsets[user_to_final[sym.section_idx]]
                vaddr = self._vaddr_for_offset(sec_file_offset + sym.offset, phdrs)
                # What: Pack new st_value at the right position in the symtab entry.
                # Why:  st_value is at offset 8 within Elf64Sym (after st_name:4 + st_info:1 + st_other:1 + st_shndx:2).
                value_offset = sym_offset + 8
                _struct.pack_into('<Q', output, value_offset, vaddr)
            sym_offset += Elf64Sym.SIZE

        return output


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/elf/writer.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.16 (ELF64 writer)
# exports: ElfWriter, DEFAULT_EXEC_BASE, PAGE_SIZE
# version: 0.1.0

# [UBELoER] — File Metadata
# Author:     eta235
# Project:    UBELoER — self-hosting native x86-64/ELF compiler for Sigil
# Version:    1.0.0
# Updated:    2026-07-25
# Status:     active
# Role:       Python stage-0 / tooling
# Stability:  stable
# ErrorModel: TODO — refuse-loudly vs propagate; state it explicitly
# Depends:    see 'Depends on' in the top docstring
# Exposes:    see 'Owns' in the top docstring
# Lines:      852
