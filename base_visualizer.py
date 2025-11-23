import math
import random

import colorsys
import numpy as np
import pygame


class BaseVisualizer:
    def __init__(self):
        pygame.init()

        # Screen setup
        self.width = 1100
        self.height = 500
        self.screen = pygame.display.set_mode((self.width, self.height), pygame.RESIZABLE)
        pygame.display.set_caption("Audio Spectrum Visualizer - Spotify Style")

        # Spotify-inspired colors
        self.bg_color = (18, 18, 18)
        self.bg_secondary = (24, 24, 24)
        self.bg_elevated = (40, 40, 40)
        self.spotify_green = (29, 185, 84)
        self.spotify_green_hover = (30, 215, 96)
        self.text_primary = (255, 255, 255)
        self.text_secondary = (179, 179, 179)
        self.text_subdued = (114, 114, 114)
        self.white = (255, 255, 255)

        # Layout
        self.sidebar_width = 280
        self.player_bar_height = 90
        self.top_bar_height = 60

        # Visualization settings
        self.visual_mode = "bars"
        self.color_scheme = "rainbow"
        self.sensitivity = 1.0
        self.smoothing = 0.8
        self.bars = 64

        # Audio/visual data containers used by visual modes
        self.audio_data = np.zeros(256)
        self.freq_data = np.zeros(self.bars)
        self.prev_freq_data = np.zeros(self.bars)

        # Particles for particle mode
        self.particles = []

        # UI elements - Spotify-style fonts
        self.font_large = pygame.font.Font(None, 52)
        self.font_medium = pygame.font.Font(None, 32)
        self.font_small = pygame.font.Font(None, 22)
        self.font_tiny = pygame.font.Font(None, 16)
        self.font_micro = pygame.font.Font(None, 14)

        # Clock for FPS
        self.clock = pygame.time.Clock()
        self.running = True

    def get_color(self, value, index, total):
        """Get color based on color scheme"""
        intensity = min(1.0, value)

        if self.color_scheme == "rainbow":
            hue = (index / total) * 360
            rgb = colorsys.hsv_to_rgb(hue / 360, 1.0, 0.5 + intensity * 0.5)
            return tuple(int(c * 255) for c in rgb)

        elif self.color_scheme == "gradient":
            hue = 200 / 360 + (index / total) * 160 / 360
            rgb = colorsys.hsv_to_rgb(hue, 1.0, 0.4 + intensity * 0.6)
            return tuple(int(c * 255) for c in rgb)

        elif self.color_scheme == "monochrome":
            brightness = int(100 + intensity * 155)
            return (brightness, brightness, brightness)

        elif self.color_scheme == "neon":
            neon_colors = [
                (0, 255, 255),
                (255, 0, 255),
                (255, 255, 0),
            ]
            base_color = neon_colors[index % 3]
            return tuple(int(c * (0.5 + intensity * 0.5)) for c in base_color)

        elif self.color_scheme == "fire":
            r = 255
            g = int(intensity * 200)
            b = 0
            return (r, g, b)

        return (255, 255, 255)

    def draw_bars(self):
        """Draw classic bar visualization"""
        bar_width = self.width / self.bars
        max_height = self.height * 0.7

        for i in range(self.bars):
            height = self.freq_data[i] * max_height
            x = i * bar_width
            y = self.height - height

            color = self.get_color(self.freq_data[i], i, self.bars)

            # Draw bar with glow effect
            for glow in range(3):
                glow_alpha = 50 - glow * 15
                glow_rect = pygame.Rect(x - glow, y - glow, bar_width + glow * 2, height + glow * 2)
                glow_color = (*color, glow_alpha)
                pygame.draw.rect(self.screen, glow_color, glow_rect)

            pygame.draw.rect(self.screen, color, (x, y, bar_width - 2, height))

    def draw_circular(self):
        """Draw circular visualization"""
        center_x = self.width // 2
        center_y = self.height // 2
        radius = min(center_x, center_y) - 100

        for i in range(self.bars):
            angle = (i / self.bars) * 2 * math.pi
            bar_height = self.freq_data[i] * radius * 0.5

            x1 = center_x + math.cos(angle) * radius
            y1 = center_y + math.sin(angle) * radius
            x2 = center_x + math.cos(angle) * (radius + bar_height)
            y2 = center_y + math.sin(angle) * (radius + bar_height)

            color = self.get_color(self.freq_data[i], i, self.bars)
            pygame.draw.line(self.screen, color, (x1, y1), (x2, y2), 3)

    def draw_text(self, text, color, x, y):
        """Draw text with antialiasing"""
        text_surface = self.font_large.render(text, True, color)
        self.screen.blit(text_surface, (x, y))

    def draw_wave(self):
        """Draw waveform visualization"""
        points = []
        mirror_points = []

        for i in range(self.bars):
            x = (i / self.bars) * self.width
            y = self.height // 2 + (self.freq_data[i] - 0.5) * self.height * 0.25
            points.append((x, y))

            mirror_y = self.height // 2 - (self.freq_data[i] - 0.5) * self.height * 0.25
            mirror_points.append((x, mirror_y))

        if len(points) > 1:
            color = self.get_color(0.8, 0, 1)
            pygame.draw.lines(self.screen, color, False, points, 3)
            pygame.draw.lines(self.screen, self.get_color(0.6, 1, 1), False, mirror_points, 3)

    def draw_mirror(self):
        """Draw mirrored bars"""
        bar_width = self.width / self.bars
        middle_y = self.height // 2
        max_height = middle_y * 0.8

        for i in range(self.bars):
            height = self.freq_data[i] * max_height
            x = i * bar_width

            color = self.get_color(self.freq_data[i], i, self.bars)

            # Top bars
            pygame.draw.rect(
                self.screen,
                color,
                (x, middle_y - height, bar_width - 2, height),
            )
            # Bottom bars
            pygame.draw.rect(
                self.screen,
                color,
                (x, middle_y, bar_width - 2, height),
            )

    def draw_particles(self):
        """Draw particle visualization"""
        # Add new particles based on audio
        average = np.mean(self.freq_data)
        if average > 0.3 * self.sensitivity:
            for _ in range(3):
                self.particles.append(
                    {
                        "x": random.randint(0, self.width),
                        "y": self.height,
                        "vx": random.uniform(-3, 3),
                        "vy": random.uniform(-10, -5),
                        "size": random.uniform(2, 6),
                        "color": self.get_color(average, random.randint(0, self.bars), self.bars),
                        "life": 1.0,
                    }
                )

        # Update and draw particles
        self.particles = [p for p in self.particles if p["life"] > 0]

        for particle in self.particles:
            particle["x"] += particle["vx"]
            particle["y"] += particle["vy"]
            particle["vy"] += 0.3  # gravity
            particle["life"] -= 0.02

            alpha = int(particle["life"] * 255)
            color = (*particle["color"][:3], alpha) if len(particle["color"]) == 3 else particle["color"]

            pygame.draw.circle(
                self.screen,
                color[:3],
                (int(particle["x"]), int(particle["y"])),
                int(particle["size"]),
            )

        # Draw faint bars in background
        self.screen.set_alpha(100)
        self.draw_bars()
        self.screen.set_alpha(255)
