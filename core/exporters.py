"""
Core export module for Holio
Handles SVG, PNG, and DXF export functionality
"""
from PIL import Image, ImageDraw
import numpy as np
import svgwrite
import ezdxf
from io import BytesIO

class Exporters:
    """Handles all export operations"""

    def create_svg_export(self, holes_data, physical_width, physical_height):
        """Create SVG output from holes data"""
        try:
            dwg = svgwrite.Drawing(size=(f'{physical_width}in', f'{physical_height}in'))

            for hole in holes_data:
                x, y, r = hole['x'], hole['y'], hole['radius']
                shape_type = hole.get('shape_type', 'Circle')

                if shape_type == 'Circle':
                    dwg.add(dwg.circle(center=(f'{x}in', f'{y}in'), r=f'{r}in', fill='black'))
                elif shape_type == 'VoronoiCell':
                    vertices = hole.get('vertices', [])
                    if vertices:
                        points = [(f'{vx}in', f'{vy}in') for vx, vy in vertices]
                        dwg.add(dwg.polygon(points, fill='black'))
                elif shape_type == 'CustomPath':
                    custom_data = hole.get('custom_shape_data', {})
                    scale_factor = hole.get('scale_factor', 1.0)
                    rotation_angle = hole.get('rotation_angle', 0.0)

                    if custom_data.get('type') == 'path':
                        g = dwg.g()
                        g.translate(x, y)
                        g.scale(scale_factor)
                        if rotation_angle != 0:
                            g.rotate(rotation_angle)

                        path_d = custom_data.get('d', '')
                        if path_d:
                            g.add(dwg.path(d=path_d, fill='black'))
                            dwg.add(g)
                else:
                    # Regular polygon
                    num_sides = hole.get('num_sides', 6)
                    rotation_angle = hole.get('rotation_angle', 0.0)
                    points = []
                    rotation_rad = np.deg2rad(rotation_angle)
                    for i in range(num_sides):
                        angle = 2 * np.pi * i / num_sides + rotation_rad
                        px = x + r * np.cos(angle)
                        py = y + r * np.sin(angle)
                        points.append((f'{px}in', f'{py}in'))
                    dwg.add(dwg.polygon(points, fill='black'))

            return dwg.tostring().encode('utf-8')
        except Exception as e:
            raise Exception(f"Error creating SVG: {str(e)}")

    def create_png_export(self, holes_data, physical_width, physical_height, width_px, height_px, supersample_factor: int = 2):
        """Create PNG output from holes data with correct aspect and square pixels.

        supersample_factor controls anti-aliasing quality (2 is good, 3-4 is ultra).
        """
        try:
            if physical_width <= 0 or physical_height <= 0:
                raise ValueError("Physical panel dimensions must be > 0")

            # Ensure the output dimensions match the panel aspect ratio
            panel_aspect = physical_width / physical_height
            if height_px <= 0:
                height_px = max(1, int(round(width_px / panel_aspect)))
            if width_px <= 0:
                width_px = max(1, int(round(height_px * panel_aspect)))

            out_aspect = width_px / height_px
            if abs(out_aspect - panel_aspect) > 1e-3:
                # Adjust height to preserve aspect
                height_px = max(1, int(round(width_px / panel_aspect)))

            canvas_w = int(width_px * supersample_factor)
            canvas_h = int(height_px * supersample_factor)

            png_img = Image.new('RGB', (canvas_w, canvas_h), 'white')
            draw = ImageDraw.Draw(png_img)

            # Use a single pixels-per-inch to avoid distortion
            ppi = canvas_w / physical_width  # equals canvas_h / physical_height due to aspect enforcement

            for hole in holes_data:
                x_in, y_in, r_in = hole['x'], hole['y'], hole['radius']
                cx_px = x_in * ppi
                cy_px = y_in * ppi
                r_px = r_in * ppi
                shape_type = hole.get('shape_type', 'Circle')

                if shape_type == 'Circle':
                    draw.ellipse((cx_px - r_px, cy_px - r_px, cx_px + r_px, cy_px + r_px), fill='black')
                elif shape_type == 'CustomPath':
                    # Fallback: render custom shapes as circles in PNG
                    draw.ellipse((cx_px - r_px, cy_px - r_px, cx_px + r_px, cy_px + r_px), fill='black')
                elif shape_type == 'VoronoiCell':
                    vertices = hole.get('vertices', [])
                    if vertices:
                        points = [(vx * ppi, vy * ppi) for vx, vy in vertices]
                        draw.polygon(points, fill='black')
                else:
                    # Regular polygon
                    num_sides = hole.get('num_sides', 6)
                    rotation_angle = hole.get('rotation_angle', 0.0)
                    points = []
                    rotation_rad = np.deg2rad(rotation_angle)
                    for i in range(num_sides):
                        angle = 2 * np.pi * i / num_sides + rotation_rad
                        px = cx_px + r_px * np.cos(angle)
                        py = cy_px + r_px * np.sin(angle)
                        points.append((px, py))
                    draw.polygon(points, fill='black')

            # Resize down with anti-aliasing
            if supersample_factor > 1:
                png_img = png_img.resize((width_px, height_px), Image.LANCZOS)

            return png_img
        except Exception as e:
            raise Exception(f"Error creating PNG: {str(e)}")

    def create_dxf_export(self, holes_data, physical_width, physical_height, precision: int | None = None):
        """Create DXF file from holes data using R2018 specification.
        precision: optional number of decimal places for DXF numeric values.
        """
        try:
            doc = ezdxf.new(dxfversion='R2018', setup=True)
            msp = doc.modelspace()

            # Set up document properties
            doc.header['$INSUNITS'] = 1  # Inches
            doc.header['$MEASUREMENT'] = 0  # Imperial
            doc.header['$LUNITS'] = 2  # Decimal units
            doc.header['$LUPREC'] = int(precision) if isinstance(precision, int) else 4  # decimal places
            doc.header['$AUNITS'] = 0  # Decimal degrees
            doc.header['$AUPREC'] = 2  # 2 decimal places

            # Create layers
            holes_layer = doc.layers.new(
                name='Holes',
                dxfattribs={
                    'color': 7, 'linetype': 'CONTINUOUS', 'lineweight': 25
                }
            )

            panel_layer = doc.layers.new(
                name='Panel',
                dxfattribs={
                    'color': 8, 'linetype': 'CONTINUOUS', 'lineweight': 35
                }
            )

            # Rounding helper
            def r(v):
                return round(v, int(precision)) if isinstance(precision, int) else v

            # Add panel outline
            outline = [(r(0), r(0)), (r(physical_width), r(0)), (r(physical_width), r(physical_height)), (r(0), r(physical_height))]
            msp.add_lwpolyline(outline, close=True, dxfattribs={'layer': 'Panel', 'color': 8})

            # Add holes
            for hole in holes_data:
                x, y, radius = hole['x'], hole['y'], hole['radius']
                y_flipped = physical_height - y
                shape_type = hole.get('shape_type', 'Circle')

                if shape_type == 'Circle':
                    msp.add_circle(
                        center=(r(x), r(y_flipped), 0.0), radius=r(radius),
                        dxfattribs={'layer': 'Holes', 'color': 7}
                    )
                elif shape_type == 'VoronoiCell':
                    vertices = hole.get('vertices', [])
                    if vertices:
                        points = [(r(vx), r(physical_height - vy)) for vx, vy in vertices]
                        msp.add_lwpolyline(points, close=True, dxfattribs={'layer': 'Holes', 'color': 7})
                else:
                    # Regular polygon
                    num_sides = hole.get('num_sides', 6)
                    rotation_angle = hole.get('rotation_angle', 0.0)
                    points = []
                    rotation_rad = np.deg2rad(rotation_angle)
                    for i in range(num_sides):
                        angle = 2 * np.pi * i / num_sides + rotation_rad
                        px = r(x + radius * np.cos(angle))
                        py = r(y_flipped + radius * np.sin(angle))
                        points.append((px, py))
                    msp.add_lwpolyline(points, close=True, dxfattribs={'layer': 'Holes', 'color': 7})

            # Set drawing extents
            if holes_data:
                min_x = min(h['x'] - h['radius'] for h in holes_data)
                max_x = max(h['x'] + h['radius'] for h in holes_data)
                min_y = min(physical_height - h['y'] - h['radius'] for h in holes_data)
                max_y = max(physical_height - h['y'] + h['radius'] for h in holes_data)

                doc.header['$EXTMIN'] = (min_x, min_y, 0.0)
                doc.header['$EXTMAX'] = (max_x, max_y, 0.0)

            text_buffer = BytesIO()
            doc.write(text_buffer)
            return text_buffer.getvalue()
        except Exception as e:
            raise Exception(f"Error creating DXF: {str(e)}")

    def get_svg_bytes(self, holes_data, physical_width, physical_height):
        """Get SVG as bytes for saving"""
        svg_data = self.create_svg_export(holes_data, physical_width, physical_height)
        return svg_data

    def get_png_bytes(self, holes_data, physical_width, physical_height, width_px, height_px, supersample_factor: int = 2):
        """Get PNG as bytes for saving"""
        png_img = self.create_png_export(holes_data, physical_width, physical_height, width_px, height_px, supersample_factor)
        buf = BytesIO()
        png_img.save(buf, format='PNG')
        return buf.getvalue()

    def get_dxf_bytes(self, holes_data, physical_width, physical_height, precision: int | None = None):
        """Get DXF as bytes for saving"""
        return self.create_dxf_export(holes_data, physical_width, physical_height, precision)
