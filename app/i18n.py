"""Interface text in Spanish and English. Every key must exist in both (tests check this)."""

from __future__ import annotations

LANGUAGES = [("Español", "es"), ("English", "en")]
UNKNOWN = "?"  # dropdown value for "don't know" (region or month)

TEXT = {
    "es": {
        "intro": "# Chile Bird ID\nSube una foto de un ave vista en Chile. El modelo reconoce la especie entre "
                 "{n} aves comunes de Chile y muestra un dato y su canto. Precisión en prueba: **{top1}** "
                 "acierta a la primera, **{top5}** entre las 5 primeras, en {photos} fotos que nunca vio. Modelo: {model}.",
        "photo": "Foto del ave",
        "region": "Región (opcional)",
        "month": "Mes (opcional)",
        "unknown": "No sé",
        "identify": "Identificar",
        "looked_at": "Lo que miró el modelo",
        "top5": "5 más probables",
        "ref_photo": "Cómo es",
        "song": "Su canto",
        "footer": "<sub>Fotos y grabaciones: colaboradores de iNaturalist, licencias Creative Commons, con crédito "
                  "en cada resultado. Textos: Wikipedia en español (CC BY-SA). La región y el mes acercan la "
                  "respuesta a las aves que de verdad se ven ahí en esa época. Si tu foto trae GPS y fecha, se "
                  "usan solos. Fichas detalladas: [avesdechile.cl](https://www.avesdechile.cl/).</sub>",
        "start": "Sube una foto de un ave para empezar.",
        "confidence": "{p} de confianza",
        "endemic": "**Endémica de Chile**",
        "native": "Nativa de Chile",
        "introduced": "Introducida en Chile",
        "iucn": "UICN: {s}",
        "chile_status": "En Chile: {s}",
        "mapuche": "Mapudungun: {s}",
        "from_wikipedia": "De Wikipedia.",
        "other_language": "Resumen disponible solo en inglés (Wikipedia).",
        "inat": "Más en iNaturalist",
        "avesdechile": "Ficha en avesdechile.cl",
        "not_sure": "> **No está seguro.** Las primeras opciones están cerca: revisa la lista. Si el ave no es "
                    "una de las {n} especies que conoce el modelo, igual elegirá una de ellas.\n\n",
        "used": "Usó {what} para ajustar la respuesta.",
        "and": " y ",
        "photo_only": "Solo la foto (sin región ni mes).",
        "u_region": "la región", "u_gps": "el GPS de la foto", "u_month": "el mes", "u_date": "la fecha de la foto",
        "crop_found": " Miró el ave que encontró (izquierda).",
        "crop_none": " El detector no encontró un ave: usó la foto completa.",
        "ref_credit": "Foto de referencia: {s}",
        "song_credit": "Grabación: {s}",
        "months": ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio", "Agosto",
                   "Septiembre", "Octubre", "Noviembre", "Diciembre"],
        "status": {"LC": "Preocupación menor", "NT": "Casi amenazada", "VU": "Vulnerable", "EN": "En peligro",
                   "CR": "En peligro crítico", "DD": "Datos insuficientes"},
    },
    "en": {
        "intro": "# Chile Bird ID\nUpload a photo of a bird seen in Chile. The model names the species out of "
                 "{n} common Chilean birds, and shows a fact and its song. Test accuracy: **{top1}** top-1, "
                 "**{top5}** top-5 on {photos} photos it never saw. Model: {model}.",
        "photo": "Bird photo",
        "region": "Region (optional)",
        "month": "Month (optional)",
        "unknown": "Don't know",
        "identify": "Identify",
        "looked_at": "What the model looked at",
        "top5": "Top 5",
        "ref_photo": "What it looks like",
        "song": "Its song",
        "footer": "<sub>Photos and recordings: iNaturalist contributors, Creative Commons licenses, credited per "
                  "result. Text: Wikipedia (CC BY-SA). Region and month nudge the guess toward birds that are "
                  "actually seen there at that time of year. If your photo has GPS and date data, they are used "
                  "automatically. Detailed species pages (Spanish): [avesdechile.cl](https://www.avesdechile.cl/).</sub>",
        "start": "Upload a photo of a bird to start.",
        "confidence": "{p} confidence",
        "endemic": "**Endemic to Chile**",
        "native": "Native in Chile",
        "introduced": "Introduced in Chile",
        "iucn": "IUCN: {s}",
        "chile_status": "Chile: {s}",
        "mapuche": "Mapudungun: {s}",
        "from_wikipedia": "From Wikipedia.",
        "other_language": "Summary only available in Spanish (Wikipedia).",
        "inat": "More on iNaturalist",
        "avesdechile": "Species page on avesdechile.cl (Spanish)",
        "not_sure": "> **Not sure.** The top guesses are close: check the list. If the bird isn't one of the "
                    "{n} species this model knows, it will still guess one of them.\n\n",
        "used": "Used {what} to adjust the guess.",
        "and": " and ",
        "photo_only": "Photo only (no region or month).",
        "u_region": "region", "u_gps": "photo GPS", "u_month": "month", "u_date": "photo date",
        "crop_found": " Looked at the bird it found (left).",
        "crop_none": " No bird found by the detector: used the whole photo.",
        "ref_credit": "Reference photo: {s}",
        "song_credit": "Recording: {s}",
        "months": ["January", "February", "March", "April", "May", "June", "July", "August",
                   "September", "October", "November", "December"],
        "status": {"LC": "Least Concern", "NT": "Near Threatened", "VU": "Vulnerable", "EN": "Endangered",
                   "CR": "Critically Endangered", "DD": "Data Deficient"},
    },
}


def pick_language(accept_language: str | None) -> str:
    """Spanish for browsers that prefer it, else English. 'es-CL,es;q=0.9,en;q=0.8' -> 'es'."""
    for part in (accept_language or "").split(","):
        code = part.split(";")[0].strip().lower()[:2]
        if code in TEXT:
            return code
    return "en"
