from fpdf import FPDF

pdf = FPDF()
pdf.add_page()
pdf.set_font("Helvetica", size=12)

texto = """Promociones especiales de Cafe Aurora - Marzo 2026.

Lunes de cortado: 20% de descuento en cortado doble todo el dia.
Martes de reposteria: compra un cafe y lleva una galleta artesanal gratis.
Miercoles de matcha: matcha latte a precio especial de $65 MXN (precio regular $78).
Jueves de cold brew: cold brew 12 horas por $50 MXN (precio regular $60).
Viernes social: 2x1 en cualquier bebida caliente despues de las 5 PM.

Valido en todas las sucursales: Roma Norte, Coyoacan y Condesa.
No acumulable con descuento de empleados.
Vigencia: 1 al 31 de marzo de 2026."""

for linea in texto.strip().split("\n"):
  pdf.cell(0, 8, linea.strip(), new_x="LMARGIN", new_y="NEXT")

pdf.output("docs/promociones_marzo_2026.pdf")
print("✅ PDF creado: docs/promociones_marzo_2026.pdf")

