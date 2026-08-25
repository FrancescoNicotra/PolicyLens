from collections.abc import Callable

from app.storage.document_catalog import (
    DocumentCatalog,
    DocumentResolutionError,
    IndexedDocument,
)


class DocumentSelectionCancelled(Exception):
    pass


def select_document(
    catalog: DocumentCatalog,
    reference: str | None = None,
    read: Callable[[str], str] = input,
    write: Callable[[str], None] = print,
) -> IndexedDocument:
    if reference is not None and reference.strip():
        return catalog.resolve(reference)

    documents = catalog.list_indexed()
    if not documents:
        raise DocumentResolutionError("No indexed documents found")
    if len(documents) == 1:
        return documents[0]

    write("Documenti indicizzati disponibili:")
    for position, document in enumerate(documents, start=1):
        write(
            f"  {position}. {document.label} "
            f"({document.page_count} pagine, {document.chunk_count} chunk)"
        )
    write('Scrivi il numero, parte del nome, oppure "esci".\n')

    while True:
        try:
            choice = read("Documento: ").strip()
        except (EOFError, KeyboardInterrupt) as error:
            raise DocumentSelectionCancelled from error

        if choice.casefold() in {"exit", "quit", "esci"}:
            raise DocumentSelectionCancelled
        if not choice:
            continue

        if choice.isdecimal():
            position = int(choice)
            if 1 <= position <= len(documents):
                return documents[position - 1]
            write(f"Scelta non valida: inserisci un numero tra 1 e {len(documents)}.")
            continue

        try:
            return catalog.resolve(choice)
        except DocumentResolutionError as error:
            write(f"{error}\n")
