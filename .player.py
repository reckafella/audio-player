import pygame
import numpy as np
import pyaudio
import os
import sys
import threading
import time
import math
import random
from pygame import gfxdraw
import colorsys
from collections import deque


class AudioVisualizer:
    def __init__(self):
        pygame.init()
        pygame.mixer.init()

        # Screen setup
        self.width = 1100
        self.height = 500
        self.screen = pygame.display.set_mode((self.width, self.height), pygame.RESIZABLE)
        pygame.display.set_caption("Audio Spectrum Visualizer - Spotify Style")

        # Spotify-inspired colors
        self.bg_color = (18, 18, 18)  # Dark background
        self.bg_secondary = (24, 24, 24)  # Slightly lighter
        self.bg_elevated = (40, 40, 40)  # Elevated surfaces
        self.spotify_green = (29, 185, 84)  # Spotify's signature green
        self.spotify_green_hover = (30, 215, 96)  # Lighter green for hover
        self.text_primary = (255, 255, 255)
        self.text_secondary = (179, 179, 179)
        self.text_subdued = (114, 114, 114)
        self.white = (255, 255, 255)

        # Layout
        self.sidebar_width = 280
        self.player_bar_height = 90
        self.top_bar_height = 60

        # Audio setup
        self.pyaudio = pyaudio.PyAudio()
        self.audio_stream = None
        self.sample_rate = 44100
        self.chunk_size = 2048
        self.fft_size = 256
        self.bars = 64

        # Visualization settings
        self.visual_mode = "bars"
        self.color_scheme = "rainbow"
        self.sensitivity = 1.0
        self.smoothing = 0.8

        # Audio data
        self.audio_data = np.zeros(self.fft_size)
        self.freq_data = np.zeros(self.bars)
        self.prev_freq_data = np.zeros(self.bars)

        # Particles for particle mode
        self.particles = []

        # Music player
        self.music_files = []
        self.current_track_index = 0
        self.is_playing = False
        self.is_paused = False
        self.is_looping = False
        self.is_shuffling = False
        self.shuffled_indices = []
        self.volume = 0.7
        self.seek_position = 0
        self.seek_amount = 5

        # Progress tracking
        self.track_position = 0
        self.track_length = 0

        # UI state
        self.show_playlist = False
        self.playlist_width = 300
        self.progress_bar_rect = None
        self.dragging_progress = False

        # Presets
        self.presets = {
            'chill': {'mode': 'wave', 'color': 'gradient', 'sensitivity': 0.8},
            'retro': {'mode': 'mirror', 'color': 'neon', 'sensitivity': 1.2},
            'party': {'mode': 'circular', 'color': 'rainbow', 'sensitivity': 1.5},
            'intense': {'mode': 'particles', 'color': 'fire', 'sensitivity': 2.0},
        }
        self.loop_mode = "off"

        # UI elements - Spotify-style fonts
        self.font_large = pygame.font.Font(None, 52)
        self.font_medium = pygame.font.Font(None, 32)
        self.font_small = pygame.font.Font(None, 22)
        self.font_tiny = pygame.font.Font(None, 16)
        self.font_micro = pygame.font.Font(None, 14)

        # Clock for FPS
        self.clock = pygame.time.Clock()
        self.running = True

        # Initialize audio stream
        self.setup_audio_stream()

        # Load demo music if available
        self.load_demo_music()

    def setup_audio_stream(self):
        """Setup microphone input for visualization"""
        try:
            self.audio_stream = self.pyaudio.open(
                format=pyaudio.paFloat32,
                channels=2,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size
            )
        except:
            print("Warning: Could not open microphone. Using music visualization only.")
            self.audio_stream = None

    def load_demo_music(self):
        """Load demo music files or create playlist"""
        # Try to find common music files
        music_dirs = [
            os.path.expanduser("~/Music"),
            os.path.expanduser("~/Desktop"),
            os.path.expanduser("~/Downloads/Music"),
            "."
        ]

        extensions = ['.mp3', '.wav', '.ogg', '.flac']
        found_files = []

        for directory in music_dirs:
            if os.path.exists(directory):
                for file in os.listdir(directory):
                    if any(file.lower().endswith(ext) for ext in extensions):
                        found_files.append(os.path.join(directory, file))

        if found_files:
            self.music_files = found_files[:500]  # Limit to 500 files
            print(f"Found {len(self.music_files)} music files")
        else:
            print("No music files found. Press 'F' to add files manually.")

    def get_color(self, value, index, total):
        """Get color based on color scheme"""
        intensity = min(1.0, value)

        if self.color_scheme == "rainbow":
            hue = (index / total) * 360
            rgb = colorsys.hsv_to_rgb(hue/360, 1.0, 0.5 + intensity * 0.5)
            return tuple(int(c * 255) for c in rgb)

        elif self.color_scheme == "gradient":
            hue = 200/360 + (index / total) * 160/360
            rgb = colorsys.hsv_to_rgb(hue, 1.0, 0.4 + intensity * 0.6)
            return tuple(int(c * 255) for c in rgb)

        elif self.color_scheme == "monochrome":
            brightness = int(100 + intensity * 155)
            return (brightness, brightness, brightness)

        elif self.color_scheme == "neon":
            neon_colors = [
                (0, 255, 255),
                (255, 0, 255),
                (255, 255, 0)
            ]
            base_color = neon_colors[index % 3]
            return tuple(int(c * (0.5 + intensity * 0.5)) for c in base_color)

        elif self.color_scheme == "fire":
            r = 255
            g = int(intensity * 200)
            b = 0
            return (r, g, b)

        return (255, 255, 255)

    def update_audio_data(self):
        """Update audio data from microphone"""
        if self.audio_stream:
            try:
                data = self.audio_stream.read(self.chunk_size, exception_on_overflow=False)
                audio_array = np.frombuffer(data, dtype=np.float32)

                # Convert to mono and apply FFT
                if len(audio_array) > 0:
                    mono = audio_array[::2]  # Take left channel
                    if len(mono) >= self.fft_size:
                        fft = np.fft.fft(mono[:self.fft_size])
                        magnitude = np.abs(fft[:self.fft_size//2])

                        # Normalize and smooth
                        self.freq_data = magnitude[:self.bars] / np.max(magnitude + 1e-10)
                        self.freq_data = self.smoothing * self.prev_freq_data + (1 - self.smoothing) * self.freq_data
                        self.freq_data *= self.sensitivity
                        self.prev_freq_data = self.freq_data.copy()
            except:
                pass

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
                glow_rect = pygame.Rect(x - glow, y - glow, bar_width + glow*2, height + glow*2)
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
            pygame.draw.rect(self.screen, color,
                           (x, middle_y - height, bar_width - 2, height))
            # Bottom bars
            pygame.draw.rect(self.screen, color,
                           (x, middle_y, bar_width - 2, height))

    def draw_particles(self):
        """Draw particle visualization"""
        # Add new particles based on audio
        average = np.mean(self.freq_data)
        if average > 0.3 * self.sensitivity:
            for _ in range(3):
                self.particles.append({
                    'x': random.randint(0, self.width),
                    'y': self.height,
                    'vx': random.uniform(-3, 3),
                    'vy': random.uniform(-10, -5),
                    'size': random.uniform(2, 6),
                    'color': self.get_color(average, random.randint(0, self.bars), self.bars),
                    'life': 1.0
                })

        # Update and draw particles
        self.particles = [p for p in self.particles if p['life'] > 0]

        for particle in self.particles:
            particle['x'] += particle['vx']
            particle['y'] += particle['vy']
            particle['vy'] += 0.3  # gravity
            particle['life'] -= 0.02

            alpha = int(particle['life'] * 255)
            color = (*particle['color'][:3], alpha) if len(particle['color']) == 3 else particle['color']

            pygame.draw.circle(self.screen, color[:3],
                             (int(particle['x']), int(particle['y'])),
                             int(particle['size']))

        # Draw faint bars in background
        self.screen.set_alpha(100)
        self.draw_bars()
        self.screen.set_alpha(255)

    def format_time(self, seconds):
        """Format seconds to MM:SS"""
        if seconds < 0:
            seconds = 0
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins}:{secs:02d}"

    def draw_progress_bar(self):
        """Draw progress bar with time display"""
        if not self.music_files:
            return

        # Progress bar background
        bar_x = 50
        bar_y = 70
        bar_width = self.width - 100
        bar_height = 8

        # Store rect for click detection
        self.progress_bar_rect = pygame.Rect(bar_x, bar_y, bar_width, bar_height)

        # Draw background
        pygame.draw.rect(self.screen, (60, 60, 80), self.progress_bar_rect, border_radius=4)

        # Draw filled portion
        if self.is_playing or self.is_paused:
            try:
                pos = pygame.mixer.music.get_pos() / 1000.0
                if pos >= 0:
                    self.track_position = pos

                # Calculate progress
                if self.track_length > 0:
                    progress = min(1.0, self.track_position / self.track_length)
                    fill_width = int(bar_width * progress)

                    # Draw gradient fill
                    for i in range(fill_width):
                        color_ratio = i / bar_width
                        r = int(0 + color_ratio * 255)
                        g = int(255 - color_ratio * 255)
                        b = int(255)
                        pygame.draw.line(self.screen, (r, g, b),
                                       (bar_x + i, bar_y),
                                       (bar_x + i, bar_y + bar_height))
            except:
                pass

        # Draw time labels
        current_time_text = self.font_small.render(
            self.format_time(self.track_position), True, (200, 200, 200))
        total_time_text = self.font_small.render(
            self.format_time(self.track_length), True, (200, 200, 200))

        self.screen.blit(current_time_text, (bar_x, bar_y + 15))
        self.screen.blit(total_time_text,
                        (bar_x + bar_width - total_time_text.get_width(), bar_y + 15))

    def draw_playlist_panel(self):
        """Draw Spotify-style queue/playlist panel"""
        if not self.show_playlist:
            return

        panel_width = 350
        panel_x = self.width - panel_width
        panel_rect = pygame.Rect(panel_x, 0, panel_width, self.height - self.player_bar_height)

        # Background
        pygame.draw.rect(self.screen, self.bg_secondary, panel_rect)

        # Header
        header_rect = pygame.Rect(panel_x, 0, panel_width, 60)
        pygame.draw.rect(self.screen, self.bg_color, header_rect)

        header_text = self.font_medium.render("Queue", True, self.text_primary)
        self.screen.blit(header_text, (panel_x + 20, 18))

        # Close button
        close_x = panel_x + panel_width - 50
        close_rect = pygame.Rect(close_x, 15, 32, 32)
        close_text = self.font_medium.render("×", True, self.text_secondary)
        self.screen.blit(close_text, (close_x + 8, 12))

        # Now playing section
        if self.music_files:
            now_playing_y = 70
            section_title = self.font_tiny.render("NOW PLAYING", True, self.text_subdued)
            self.screen.blit(section_title, (panel_x + 20, now_playing_y))

            # Current track with highlight
            current_track = os.path.basename(self.music_files[self.current_track_index])
            if len(current_track) > 35:
                current_track = current_track[:32] + "..."

            track_rect = pygame.Rect(panel_x + 12, now_playing_y + 24, panel_width - 24, 56)
            pygame.draw.rect(self.screen, self.bg_elevated, track_rect, border_radius=4)

            # Green indicator bar
            pygame.draw.rect(self.screen, self.spotify_green,
                           (panel_x + 12, now_playing_y + 24, 4, 56), border_radius=2)

            track_text = self.font_small.render(current_track, True, self.text_primary)
            self.screen.blit(track_text, (panel_x + 24, now_playing_y + 36))

            artist = self.font_tiny.render("Unknown Artist", True, self.text_secondary)
            self.screen.blit(artist, (panel_x + 24, now_playing_y + 58))

        # Next in queue
        queue_y = 180
        queue_title = self.font_tiny.render("NEXT IN QUEUE", True, self.text_subdued)
        self.screen.blit(queue_title, (panel_x + 20, queue_y))

        # Draw queue items
        y_offset = queue_y + 24
        for i in range(len(self.music_files)):
            if i == self.current_track_index:
                continue

            if y_offset > self.height - self.player_bar_height - 60:
                break

            track_name = os.path.basename(self.music_files[i])
            if len(track_name) > 35:
                track_name = track_name[:32] + "..."

            # Track item background on hover
            item_rect = pygame.Rect(panel_x + 12, y_offset, panel_width - 24, 48)

            # Track number and name
            num_text = self.font_tiny.render(f"{i+1}", True, self.text_subdued)
            self.screen.blit(num_text, (panel_x + 20, y_offset + 12))

            track_text = self.font_tiny.render(track_name, True, self.text_secondary)
            self.screen.blit(track_text, (panel_x + 48, y_offset + 8))

            artist = self.font_micro.render("Unknown Artist", True, self.text_subdued)
            self.screen.blit(artist, (panel_x + 48, y_offset + 26))

            # Draw remove button (X)
            x_btn_x = panel_x + panel_width - 40
            x_btn_y = y_offset + 12
            x_btn_rect = pygame.Rect(x_btn_x, x_btn_y, 24, 24)

            # X background circle on hover effect (draw always for visibility)
            pygame.draw.circle(self.screen, self.bg_elevated, (x_btn_x + 12, x_btn_y + 12), 10)

            # Draw X
            x_size = 6
            x_center_x = x_btn_x + 12
            x_center_y = x_btn_y + 12
            pygame.draw.line(self.screen, self.text_subdued,
                           (x_center_x - x_size, x_center_y - x_size),
                           (x_center_x + x_size, x_center_y + x_size), 2)
            pygame.draw.line(self.screen, self.text_subdued,
                           (x_center_x - x_size, x_center_y + x_size),
                           (x_center_x + x_size, x_center_y - x_size), 2)

            y_offset += 52

    def draw_preset_buttons(self):
        """Draw Spotify-style preset cards"""
        presets = ['chill', 'party', 'intense', 'retro']
        preset_labels = {'chill': 'Chill Vibes', 'party': 'Party Mode',
                        'intense': 'Intense', 'retro': 'Retro Waves'}
        preset_colors = {
            'chill': (41, 98, 255),
            'party': (233, 30, 99),
            'intense': (255, 87, 34),
            'retro': (156, 39, 176)
        }

        card_width = 180
        card_height = 180
        spacing = 20
        start_x = self.sidebar_width + 40
        start_y = 100

        for i, preset in enumerate(presets):
            col = i % 2
            row = i // 2
            x = start_x + col * (card_width + spacing)
            y = start_y + row * (card_height + spacing)

            # Check if active
            preset_config = self.presets[preset]
            is_active = (self.visual_mode == preset_config['mode'] and
                        self.color_scheme == preset_config['color'])

            # Card background
            card_rect = pygame.Rect(x, y, card_width, card_height)
            bg_color = self.bg_elevated if not is_active else self.bg_secondary
            pygame.draw.rect(self.screen, bg_color, card_rect, border_radius=8)

            # Hover effect simulation (green border if active)
            if is_active:
                pygame.draw.rect(self.screen, self.spotify_green, card_rect, 3, border_radius=8)

            # Gradient-like top section
            gradient_rect = pygame.Rect(x, y, card_width, 120)
            pygame.draw.rect(self.screen, preset_colors[preset], gradient_rect, border_radius=8)

            # Icon overlay - draw custom icons
            icon_center_x = x + card_width // 2
            icon_center_y = y + 60

            if preset == 'chill':
                # Wave icon
                wave_points = [(icon_center_x - 20, icon_center_y),
                              (icon_center_x - 10, icon_center_y - 10),
                              (icon_center_x, icon_center_y),
                              (icon_center_x + 10, icon_center_y + 10),
                              (icon_center_x + 20, icon_center_y)]
                pygame.draw.lines(self.screen, self.white, False, wave_points, 4)
            elif preset == 'party':
                # Star burst
                for angle in range(0, 360, 45):
                    rad = 3.14159 * angle / 180
                    x1 = icon_center_x + 10 * (1 if angle % 90 == 0 else 0.7) * math.cos(rad)
                    y1 = icon_center_y + 10 * (1 if angle % 90 == 0 else 0.7) * math.sin(rad)
                    pygame.draw.line(self.screen, self.white, (icon_center_x, icon_center_y),
                                   (x1, y1), 3)
            elif preset == 'intense':
                # Flame shape
                pygame.draw.polygon(self.screen, self.white, [
                    (icon_center_x, icon_center_y - 15),
                    (icon_center_x - 8, icon_center_y + 10),
                    (icon_center_x, icon_center_y + 5),
                    (icon_center_x + 8, icon_center_y + 10)
                ])
            else:  # retro
                # Pixel square
                pygame.draw.rect(self.screen, self.white,
                               (icon_center_x - 12, icon_center_y - 12, 24, 24), 3)

            # Label
            label = self.font_small.render(preset_labels[preset], True, self.text_primary)
            self.screen.blit(label, (x + 12, y + 135))

            # Description
            desc = self.font_micro.render(f"{preset_config['mode']} · {preset_config['color']}",
                                         True, self.text_subdued)
            self.screen.blit(desc, (x + 12, y + 158))

    def draw_volume_control(self):
        """Draw volume slider"""
        # Volume label
        vol_text = self.font_small.render("Volume", True, (200, 200, 200))
        self.screen.blit(vol_text, (10, self.height - 220))

        # Volume slider
        slider_x = 10
        slider_y = self.height - 195
        slider_width = 150
        slider_height = 6

        # Background
        pygame.draw.rect(self.screen, (60, 60, 80),
                        (slider_x, slider_y, slider_width, slider_height),
                        border_radius=3)

        # Fill
        fill_width = int(slider_width * self.volume)
        pygame.draw.rect(self.screen, (0, 255, 255),
                        (slider_x, slider_y, fill_width, slider_height),
                        border_radius=3)

        # Thumb
        thumb_x = slider_x + fill_width
        pygame.draw.circle(self.screen, (255, 255, 255), (thumb_x, slider_y + 3), 8)

        # Volume percentage
        vol_pct = self.font_small.render(f"{int(self.volume * 100)}%", True, (200, 200, 200))
        self.screen.blit(vol_pct, (slider_x + slider_width + 10, self.height - 200))

    def draw_spotify_sidebar(self):
        """Draw Spotify-style sidebar"""
        sidebar_rect = pygame.Rect(0, 0, self.sidebar_width, self.height - self.player_bar_height)
        pygame.draw.rect(self.screen, self.bg_color, sidebar_rect)

        # Logo area
        logo_text = self.font_large.render("AUDIO", True, self.text_primary)
        self.screen.blit(logo_text, (20, 20))

        # Draw logo icon (musical note)
        icon_rect = pygame.Rect(20, 62, 30, 3)
        pygame.draw.rect(self.screen, self.spotify_green, icon_rect, border_radius=2)

        # Menu items
        menu_items = [
            ("Home", 90),
            ("Search", 130),
            ("Your Library", 170)
        ]

        # Draw menu item indicators
        for i, (item, y) in enumerate(menu_items):
            # Draw small circle indicator
            pygame.draw.circle(self.screen, self.text_subdued, (28, y + 8), 3)

        for item, y in menu_items:
            text = self.font_small.render(item, True, self.text_secondary)
            self.screen.blit(text, (20, y))

        # Separator
        pygame.draw.line(self.screen, self.bg_elevated,
                        (20, 220), (self.sidebar_width - 20, 220), 1)

        # Playlist section
        playlist_title = self.font_small.render("PLAYLISTS", True, self.text_subdued)
        self.screen.blit(playlist_title, (20, 240))

        # Create Playlist button
        create_btn_rect = pygame.Rect(20, 270, self.sidebar_width - 40, 36)
        pygame.draw.rect(self.screen, self.bg_elevated, create_btn_rect, border_radius=4)

        # Draw plus icon
        plus_size = 12
        plus_x = 30
        plus_y = 278 + 8
        pygame.draw.line(self.screen, self.text_secondary,
                        (plus_x, plus_y), (plus_x + plus_size, plus_y), 2)
        pygame.draw.line(self.screen, self.text_secondary,
                        (plus_x + plus_size//2, plus_y - plus_size//2),
                        (plus_x + plus_size//2, plus_y + plus_size//2), 2)

        create_text = self.font_tiny.render("Create Playlist", True, self.text_secondary)
        self.screen.blit(create_text, (50, 278))

    def draw_spotify_player_bar(self):
        """Draw Spotify-style player bar at bottom"""
        player_rect = pygame.Rect(0, self.height - self.player_bar_height,
                                  self.width, self.player_bar_height)
        pygame.draw.rect(self.screen, self.bg_secondary, player_rect)

        # Separator line
        pygame.draw.line(self.screen, self.bg_elevated,
                        (0, self.height - self.player_bar_height),
                        (self.width, self.height - self.player_bar_height), 1)

        # Left: Now playing info with album art
        if self.music_files:
            # Album art placeholder
            art_size = 56
            art_x = 16
            art_y = self.height - self.player_bar_height + 16
            art_rect = pygame.Rect(art_x, art_y, art_size, art_size)
            pygame.draw.rect(self.screen, self.bg_elevated, art_rect, border_radius=4)

            # Music note icon in album art (draw simple note)
            note_x = art_rect.centerx - 6
            note_y = art_rect.centery - 8
            # Note head
            pygame.draw.circle(self.screen, self.text_subdued, (note_x, note_y + 12), 5)
            # Note stem
            pygame.draw.line(self.screen, self.text_subdued,
                           (note_x + 4, note_y + 12), (note_x + 4, note_y - 8), 2)

            # Track info
            track_name = os.path.basename(self.music_files[self.current_track_index])
            if len(track_name) > 35:
                track_name = track_name[:32] + "..."

            track_text = self.font_small.render(track_name, True, self.text_primary)
            self.screen.blit(track_text, (art_x + art_size + 12, art_y + 8))

            artist_text = self.font_tiny.render("Unknown Artist", True, self.text_secondary)
            self.screen.blit(artist_text, (art_x + art_size + 12, art_y + 32))

        # Center: Playback controls
        self.draw_spotify_controls()

        # Right: Volume control
        self.draw_spotify_volume()

    def draw_spotify_controls(self):
        """Draw Spotify-style playback controls in center"""
        center_x = self.width // 2
        controls_y = self.height - self.player_bar_height + 12

        # Control buttons
        button_size = 32
        spacing = 16

        # Previous button
        prev_x = center_x - button_size * 2 - spacing * 2
        prev_rect = pygame.Rect(prev_x, controls_y, button_size, button_size)
        # Draw previous icon (two triangles pointing left)
        tri_y = controls_y + button_size // 2
        pygame.draw.polygon(self.screen, self.text_secondary, [
            (prev_x + 8, tri_y - 6),
            (prev_x + 8, tri_y + 6),
            (prev_x + 2, tri_y)
        ])
        pygame.draw.polygon(self.screen, self.text_secondary, [
            (prev_x + 15, tri_y - 6),
            (prev_x + 15, tri_y + 6),
            (prev_x + 9, tri_y)
        ])

        # Play/Pause button (larger, with Spotify green)
        play_size = 40
        play_x = center_x - play_size // 2
        play_y = controls_y - 4
        play_rect = pygame.Rect(play_x, play_y, play_size, play_size)
        pygame.draw.circle(self.screen, self.spotify_green,
                         (play_x + play_size // 2, play_y + play_size // 2), play_size // 2)

        # Draw play/pause icon
        icon_center_x = play_x + play_size // 2
        icon_center_y = play_y + play_size // 2

        if self.is_playing:
            # Pause icon (two bars)
            bar_width = 3
            bar_height = 12
            bar_spacing = 4
            pygame.draw.rect(self.screen, self.bg_color,
                           (icon_center_x - bar_spacing - bar_width, icon_center_y - bar_height//2,
                            bar_width, bar_height))
            pygame.draw.rect(self.screen, self.bg_color,
                           (icon_center_x + bar_spacing, icon_center_y - bar_height//2,
                            bar_width, bar_height))
        else:
            # Play icon (triangle)
            tri_size = 10
            pygame.draw.polygon(self.screen, self.bg_color, [
                (icon_center_x - 4, icon_center_y - tri_size),
                (icon_center_x - 4, icon_center_y + tri_size),
                (icon_center_x + 8, icon_center_y)
            ])

        # Next button
        next_x = center_x + button_size + spacing
        next_rect = pygame.Rect(next_x, controls_y, button_size, button_size)
        # Draw next icon (two triangles pointing right)
        tri_y = controls_y + button_size // 2
        pygame.draw.polygon(self.screen, self.text_secondary, [
            (next_x + 8, tri_y - 6),
            (next_x + 8, tri_y + 6),
            (next_x + 14, tri_y)
        ])
        pygame.draw.polygon(self.screen, self.text_secondary, [
            (next_x + 15, tri_y - 6),
            (next_x + 15, tri_y + 6),
            (next_x + 21, tri_y)
        ])

        # Progress bar (below controls)
        self.draw_spotify_progress_bar()

    def draw_spotify_progress_bar(self):
        """Draw Spotify-style progress bar"""
        if not self.music_files:
            return

        bar_y = self.height - self.player_bar_height + 60
        bar_x = self.width // 2 - 300
        bar_width = 600
        bar_height = 4

        self.progress_bar_rect = pygame.Rect(bar_x, bar_y, bar_width, bar_height)

        # Background
        pygame.draw.rect(self.screen, self.bg_elevated, self.progress_bar_rect, border_radius=2)

        # Progress fill
        if self.is_playing or self.is_paused:
            try:
                pos = pygame.mixer.music.get_pos() / 1000.0
                if pos >= 0:
                    self.track_position = pos

                if self.track_length > 0:
                    progress = min(1.0, self.track_position / self.track_length)
                    fill_width = int(bar_width * progress)

                    fill_rect = pygame.Rect(bar_x, bar_y, fill_width, bar_height)
                    pygame.draw.rect(self.screen, self.spotify_green, fill_rect, border_radius=2)

                    # Progress thumb
                    thumb_x = bar_x + fill_width
                    pygame.draw.circle(self.screen, self.white, (thumb_x, bar_y + 2), 6)
            except:
                pass

        # Time labels
        current_text = self.font_micro.render(self.format_time(self.track_position),
                                              True, self.text_subdued)
        total_text = self.font_micro.render(self.format_time(self.track_length),
                                           True, self.text_subdued)

        self.screen.blit(current_text, (bar_x - 45, bar_y - 2))
        self.screen.blit(total_text, (bar_x + bar_width + 8, bar_y - 2))

    def draw_spotify_volume(self):
        """Draw Spotify-style volume control"""
        vol_x = self.width - 200
        vol_y = self.height - self.player_bar_height + 32

        # Volume icon (speaker shape)
        speaker_x = vol_x + 4
        speaker_y = vol_y + 2
        # Speaker base
        pygame.draw.polygon(self.screen, self.text_secondary, [
            (speaker_x, speaker_y - 4),
            (speaker_x + 4, speaker_y - 4),
            (speaker_x + 8, speaker_y - 8),
            (speaker_x + 8, speaker_y + 8),
            (speaker_x + 4, speaker_y + 4),
            (speaker_x, speaker_y + 4)
        ])

        # Volume waves
        if self.volume > 0:
            arc_x = speaker_x + 10
            if self.volume > 0.3:
                pygame.draw.arc(self.screen, self.text_secondary,
                               (arc_x, speaker_y - 6, 8, 12), -0.5, 0.5, 2)
            if self.volume > 0.6:
                pygame.draw.arc(self.screen, self.text_secondary,
                               (arc_x + 3, speaker_y - 8, 10, 16), -0.5, 0.5, 2)

        # Volume slider
        slider_x = vol_x + 32
        slider_width = 100
        slider_height = 4
        slider_y = vol_y + 6

        # Background
        pygame.draw.rect(self.screen, self.bg_elevated,
                        (slider_x, slider_y, slider_width, slider_height), border_radius=2)

        # Fill
        fill_width = int(slider_width * self.volume)
        pygame.draw.rect(self.screen, self.spotify_green,
                        (slider_x, slider_y, fill_width, slider_height), border_radius=2)

        # Thumb
        thumb_x = slider_x + fill_width
        pygame.draw.circle(self.screen, self.white, (thumb_x, slider_y + 2), 6)

    def draw_ui(self):
        """Draw user interface elements"""
        # Draw sidebar
        self.draw_spotify_sidebar()

        # Draw player bar at bottom
        self.draw_spotify_player_bar()

        # Draw preset buttons in main area
        self.draw_preset_buttons()

        # Old volume control removed (now in player bar)

        # Draw minimal status info in main area
        status_y = self.height - self.player_bar_height - 40
        status_x = self.sidebar_width + 40
        status_text = f"{self.current_track_index + 1}/{len(self.music_files)}"
        self.draw_text(status_text, self.text_secondary, status_x, status_y)

        # Draw status badges
        badge_x = self.sidebar_width + 40
        badge_y = self.height - self.player_bar_height - 80

        if self.loop_mode != "off":
            # Show loop mode badge
            loop_label = f"LOOP: {self.loop_mode.upper()}"
            badge_width = 95 if self.loop_mode == "one" else 85
            loop_badge = pygame.Rect(badge_x, badge_y, badge_width, 28)
            pygame.draw.rect(self.screen, self.bg_elevated, loop_badge, border_radius=14)
            pygame.draw.rect(self.screen, self.spotify_green, loop_badge, 2, border_radius=14)
            # Draw loop icon (circular arrows)
            loop_icon_x = badge_x + 12
            loop_icon_y = badge_y + 14
            pygame.draw.arc(self.screen, self.spotify_green,
                           (loop_icon_x - 6, loop_icon_y - 6, 12, 12), 0, 5, 2)
            loop_text = self.font_tiny.render(loop_label, True, self.spotify_green)
            self.screen.blit(loop_text, (badge_x + 22, badge_y + 6))
            badge_x += badge_width + 10

        if self.is_shuffling:
            shuffle_badge = pygame.Rect(badge_x, badge_y, 85, 28)
            pygame.draw.rect(self.screen, self.bg_elevated, shuffle_badge, border_radius=14)
            pygame.draw.rect(self.screen, self.spotify_green, shuffle_badge, 2, border_radius=14)
            # Draw shuffle icon (crossed arrows)
            shuf_x = badge_x + 12
            shuf_y = badge_y + 14
            pygame.draw.line(self.screen, self.spotify_green,
                           (shuf_x - 4, shuf_y - 4), (shuf_x + 4, shuf_y + 4), 2)
            pygame.draw.line(self.screen, self.spotify_green,
                           (shuf_x - 4, shuf_y + 4), (shuf_x + 4, shuf_y - 4), 2)
            shuffle_text = self.font_tiny.render("SHUFFLE", True, self.spotify_green)
            self.screen.blit(shuffle_text, (badge_x + 22, badge_y + 6))

        # Draw current mode info
        mode_info = f"{self.visual_mode.title()} • {self.color_scheme.title()}"
        mode_text = self.font_tiny.render(mode_info, True, self.text_subdued)
        self.screen.blit(mode_text, (self.sidebar_width + 40, 60))

        # Draw playlist panel
        self.draw_playlist_panel()

    def handle_events(self):
        """Handle pygame events"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False

                elif event.key == pygame.K_SPACE:
                    self.toggle_play_pause()

                elif event.key == pygame.K_n:
                    self.next_track()

                elif event.key == pygame.K_p:
                    self.previous_track()

                elif event.key == pygame.K_l:
                    self.cycle_loop_mode()

                elif event.key == pygame.K_s:
                    self.toggle_shuffle()

                elif event.key == pygame.K_m:
                    self.cycle_mode()

                elif event.key == pygame.K_c:
                    self.cycle_color()

                elif event.key == pygame.K_UP:
                    self.sensitivity = min(2.0, self.sensitivity + 0.1)

                elif event.key == pygame.K_DOWN:
                    self.sensitivity = max(0.5, self.sensitivity - 0.1)

                elif event.key == pygame.K_f:
                    self.add_files_dialog()

                elif event.key == pygame.K_TAB:
                    self.show_playlist = not self.show_playlist

                elif event.key == pygame.K_1:
                    self.apply_preset('chill')

                elif event.key == pygame.K_2:
                    self.apply_preset('party')

                elif event.key == pygame.K_3:
                    self.apply_preset('intense')

                elif event.key == pygame.K_4:
                    self.apply_preset('retro')

                elif event.key == pygame.K_LEFT:
                    self.seek_backward()

                elif event.key == pygame.K_RIGHT:
                    self.seek_forward()

                elif event.key == pygame.K_LEFTBRACKET:  # [ key
                    self.seek_backward(5)

                elif event.key == pygame.K_RIGHTBRACKET:  # ] key
                    self.seek_forward(5)

                elif event.key == pygame.K_DELETE or event.key == pygame.K_BACKSPACE:
                    if self.show_playlist and len(self.music_files) > 0:
                        self.remove_current_track()

                elif event.key == pygame.K_r:
                    # Clear playlist
                    if pygame.key.get_mods() & pygame.KMOD_CTRL:
                        self.clear_playlist()

            elif event.type == pygame.VIDEORESIZE:
                self.width, self.height = event.w, event.h
                self.screen = pygame.display.set_mode((self.width, self.height), pygame.RESIZABLE)

            elif event.type == pygame.MOUSEBUTTONDOWN:
                mouse_pos = pygame.mouse.get_pos()

                # Check progress bar click
                if self.progress_bar_rect and self.progress_bar_rect.collidepoint(mouse_pos):
                    self.seek_to_position(mouse_pos)

                # Check queue panel close button and items
                if self.show_playlist:
                    panel_width = 350
                    panel_x = self.width - panel_width

                    # Close button
                    close_x = panel_x + panel_width - 50
                    close_rect = pygame.Rect(close_x, 15, 32, 32)
                    if close_rect.collidepoint(mouse_pos):
                        self.show_playlist = False

                    # Check queue item clicks
                    queue_y = 180
                    y_offset = queue_y + 24
                    for i in range(len(self.music_files)):
                        if i == self.current_track_index:
                            continue

                        if y_offset > self.height - self.player_bar_height - 60:
                            break

                        item_rect = pygame.Rect(panel_x + 12, y_offset, panel_width - 24, 48)
                        if item_rect.collidepoint(mouse_pos):
                            self.current_track_index = i
                            self.play_current_track()
                            break

                        y_offset += 52

                    # Check for remove track button (X) in queue items
                    queue_y = 180
                    y_offset = queue_y + 24
                    for i in range(len(self.music_files)):
                        if i == self.current_track_index:
                            continue

                        if y_offset > self.height - self.player_bar_height - 60:
                            break

                        # X button on right side of each track
                        x_btn_rect = pygame.Rect(panel_x + panel_width - 40, y_offset + 12, 24, 24)
                        if x_btn_rect.collidepoint(mouse_pos):
                            self.remove_track(i)
                            break

                        y_offset += 52

                # Check preset card clicks (Spotify-style cards)
                presets = ['chill', 'party', 'intense', 'retro']
                card_width = 180
                card_height = 180
                spacing = 20
                start_x = self.sidebar_width + 40
                start_y = 100

                for i, preset in enumerate(presets):
                    col = i % 2
                    row = i // 2
                    x = start_x + col * (card_width + spacing)
                    y = start_y + row * (card_height + spacing)
                    card_rect = pygame.Rect(x, y, card_width, card_height)
                    if card_rect.collidepoint(mouse_pos):
                        self.apply_preset(preset)
                        break

                # Check Spotify-style volume slider
                vol_x = self.width - 200
                vol_y = self.height - self.player_bar_height + 32
                slider_x = vol_x + 32
                slider_width = 100
                slider_y = vol_y + 6
                slider_rect = pygame.Rect(slider_x, slider_y - 8, slider_width, 20)
                if slider_rect.collidepoint(mouse_pos):
                    self.update_spotify_volume(mouse_pos)

                # Check play/pause button
                center_x = self.width // 2
                play_y = self.height - self.player_bar_height + 8
                play_size = 40
                play_center = (center_x, play_y + play_size // 2)
                dist = ((mouse_pos[0] - play_center[0])**2 + (mouse_pos[1] - play_center[1])**2)**0.5
                if dist <= play_size // 2:
                    self.toggle_play_pause()

                # Check prev/next buttons
                button_size = 32
                spacing = 16
                prev_x = center_x - button_size * 2 - spacing * 2
                next_x = center_x + button_size + spacing
                controls_y = self.height - self.player_bar_height + 12

                prev_center = (prev_x + button_size // 2, controls_y + button_size // 2)
                next_center = (next_x + button_size // 2, controls_y + button_size // 2)

                prev_dist = ((mouse_pos[0] - prev_center[0])**2 + (mouse_pos[1] - prev_center[1])**2)**0.5
                next_dist = ((mouse_pos[0] - next_center[0])**2 + (mouse_pos[1] - next_center[1])**2)**0.5

                if prev_dist <= button_size // 2:
                    self.previous_track()
                elif next_dist <= button_size // 2:
                    self.next_track()

            elif event.type == pygame.MOUSEMOTION:
                if pygame.mouse.get_pressed()[0]:  # Left button held
                    mouse_pos = pygame.mouse.get_pos()
                    # Update volume if dragging
                    vol_x = self.width - 200
                    vol_y = self.height - self.player_bar_height + 32
                    slider_x = vol_x + 32
                    slider_width = 100
                    slider_y = vol_y + 6
                    slider_rect = pygame.Rect(slider_x, slider_y - 8, slider_width, 20)
                    if slider_rect.collidepoint(mouse_pos):
                        self.update_spotify_volume(mouse_pos)

    def toggle_play_pause(self):
        """Toggle play/pause"""
        if not self.music_files:
            return

        if self.is_paused:
            pygame.mixer.music.unpause()
            self.is_paused = False
            self.is_playing = True
        elif self.is_playing:
            pygame.mixer.music.pause()
            self.is_paused = True
        else:
            self.play_current_track()

    def play_current_track(self):
        """Play current track"""
        if self.music_files:
            try:
                pygame.mixer.music.load(self.music_files[self.current_track_index])
                pygame.mixer.music.set_volume(self.volume)
                pygame.mixer.music.play()
                self.is_playing = True
                self.is_paused = False
                self.track_position = 0

                # Get track length
                try:
                    sound = pygame.mixer.Sound(self.music_files[self.current_track_index])
                    self.track_length = sound.get_length()
                except:
                    # Fallback: estimate from file size (rough estimate)
                    self.track_length = 180  # Default to 3 minutes
            except Exception as e:
                print(f"Error playing {self.music_files[self.current_track_index]}: {e}")

    def next_track(self):
        """Play next track"""
        if not self.music_files:
            return

        if self.is_shuffling and self.shuffled_indices:
            current_idx = self.shuffled_indices.index(self.current_track_index)
            if current_idx < len(self.shuffled_indices) - 1:
                self.current_track_index = self.shuffled_indices[current_idx + 1]
            else:
                self.current_track_index = self.shuffled_indices[0]
        else:
            self.current_track_index = (self.current_track_index + 1) % len(self.music_files)

        self.play_current_track()

    def previous_track(self):
        """Play previous track"""
        if not self.music_files:
            return

        if self.is_shuffling and self.shuffled_indices:
            current_idx = self.shuffled_indices.index(self.current_track_index)
            if current_idx > 0:
                self.current_track_index = self.shuffled_indices[current_idx - 1]
            else:
                self.current_track_index = self.shuffled_indices[-1]
        else:
            self.current_track_index = (self.current_track_index - 1) % len(self.music_files)

        self.play_current_track()

    def cycle_loop_mode(self):
        """Cycle through loop modes: off -> one -> all -> off"""
        modes = ["off", "one", "all"]
        current_index = modes.index(self.loop_mode)
        self.loop_mode = modes[(current_index + 1) % len(modes)]
        print(f"Loop mode: {self.loop_mode.upper()}")

    def toggle_shuffle(self):
        """Toggle shuffle mode"""
        self.is_shuffling = not self.is_shuffling
        if self.is_shuffling:
            self.shuffled_indices = list(range(len(self.music_files)))
            random.shuffle(self.shuffled_indices)
        else:
            self.shuffled_indices = []

    def cycle_mode(self):
        """Cycle through visualization modes"""
        modes = ["particles", "bars", "circular", "wave", "mirror"]
        current_index = modes.index(self.visual_mode)
        self.visual_mode = modes[(current_index + 1) % len(modes)]

    def cycle_color(self):
        """Cycle through color schemes"""
        schemes = ["rainbow", "gradient", "monochrome", "neon", "fire"]
        current_index = schemes.index(self.color_scheme)
        self.color_scheme = schemes[(current_index + 1) % len(schemes)]

    def seek_to_position(self, mouse_pos):
        """Seek to a position in the track"""
        if not self.progress_bar_rect or self.track_length == 0:
            return

        relative_x = mouse_pos[0] - self.progress_bar_rect.x
        progress = relative_x / self.progress_bar_rect.width
        progress = max(0.0, min(1.0, progress))

        new_position = progress * self.track_length

        # Stop and restart music at new position
        if self.is_playing or self.is_paused:
            pygame.mixer.music.play(start=new_position)
            if self.is_paused:
                pygame.mixer.music.pause()
            self.track_position = new_position

    def update_volume(self, mouse_pos):
        """Update volume based on mouse position (old method, kept for compatibility)"""
        slider_x = 10
        slider_width = 150

        relative_x = mouse_pos[0] - slider_x
        self.volume = max(0.0, min(1.0, relative_x / slider_width))
        pygame.mixer.music.set_volume(self.volume)

    def update_spotify_volume(self, mouse_pos):
        """Update volume based on Spotify-style volume slider"""
        vol_x = self.width - 200
        slider_x = vol_x + 32
        slider_width = 100

        relative_x = mouse_pos[0] - slider_x
        self.volume = max(0.0, min(1.0, relative_x / slider_width))
        pygame.mixer.music.set_volume(self.volume)

    def seek_forward(self, seconds=None):
        """Seek forward in current track"""
        if seconds is None:
            seconds = self.seek_amount

        if self.is_playing or self.is_paused:
            new_pos = self.track_position + seconds
            if new_pos < self.track_length:
                try:
                    pygame.mixer.music.play(start=new_pos)
                    if self.is_paused:
                        pygame.mixer.music.pause()
                    self.track_position = new_pos
                    print(f"Seeked forward {seconds}s")
                except:
                    pass
            else:
                # Jump to next track if seeking beyond end
                self.next_track()

    def seek_backward(self, seconds=None):
        """Seek backward in current track"""
        if seconds is None:
            seconds = self.seek_amount

        if self.is_playing or self.is_paused:
            new_pos = max(0, self.track_position - seconds)
            try:
                pygame.mixer.music.play(start=new_pos)
                if self.is_paused:
                    pygame.mixer.music.pause()
                self.track_position = new_pos
                print(f"Seeked backward {seconds}s")
            except:
                pass

    def remove_track(self, index):
        """Remove a track from the playlist"""
        if 0 <= index < len(self.music_files):
            removed_track = os.path.basename(self.music_files[index])
            self.music_files.pop(index)

            # Adjust current track index
            if index < self.current_track_index:
                self.current_track_index -= 1
            elif index == self.current_track_index:
                # Current track was removed
                if len(self.music_files) > 0:
                    self.current_track_index = min(self.current_track_index, len(self.music_files) - 1)
                    if self.is_playing:
                        self.play_current_track()
                else:
                    self.is_playing = False
                    self.is_paused = False

            print(f"Removed: {removed_track}")

    def remove_current_track(self):
        """Remove the currently playing track"""
        if len(self.music_files) > 0:
            self.remove_track(self.current_track_index)

    def clear_playlist(self):
        """Clear all tracks from playlist"""
        if len(self.music_files) > 0:
            self.music_files.clear()
            self.current_track_index = 0
            self.is_playing = False
            self.is_paused = False
            print("Playlist cleared")

    def apply_preset(self, preset_name):
        """Apply a preset configuration"""
        if preset_name in self.presets:
            preset = self.presets[preset_name]
            self.visual_mode = preset['mode']
            self.color_scheme = preset['color']
            self.sensitivity = preset['sensitivity']
            print(f"Applied preset: {preset_name.upper()}")

    def add_files_dialog(self):
        """Open file dialog using tkinter"""
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)

            files = filedialog.askopenfilenames(
                title="Select Audio Files",
                filetypes=[("Audio Files", "*.mp3 *.wav *.ogg *.flac"), ("All Files", "*.*")]
            )

            root.destroy()

            if files:
                self.music_files.extend(files)
                print(f"Added {len(files)} files to playlist")
                if len(self.music_files) == len(files):  # First files added
                    self.play_current_track()
        except ImportError:
            print("tkinter not available, please add files manually via command line")
            # Fallback to console input
            print("\nAdd music files:")
            print("Enter file paths (one per line), empty line to finish:")

            files = []
            while True:
                try:
                    path = input().strip()
                    if not path:
                        break
                    if os.path.exists(path):
                        files.append(path)
                        print(f"Added: {path}")
                    else:
                        print(f"File not found: {path}")
                except:
                    break

            if files:
                self.music_files.extend(files)
                print(f"Added {len(files)} files to playlist")

    def check_music_end(self):
        """Check if music ended and play next"""
        if self.is_playing and not self.is_paused:
            if not pygame.mixer.music.get_busy():
                if self.loop_mode == "one":
                    # Loop current track
                    self.play_current_track()
                elif self.loop_mode == "all":
                    # Play next track (will loop back to first)
                    self.next_track()
                else:
                    # No loop - stop at end of playlist
                    if self.current_track_index < len(self.music_files) - 1:
                        self.next_track()
                    else:
                        self.is_playing = False

    def run(self):
        """Main game loop"""
        while self.running:
            self.handle_events()
            self.update_audio_data()
            self.check_music_end()

            # Clear screen with Spotify dark background
            self.screen.fill(self.bg_color)

            # Create visualization area (excluding sidebar and player bar)
            viz_surface = pygame.Surface((self.width - self.sidebar_width,
                                         self.height - self.player_bar_height))
            viz_surface.fill(self.bg_color)

            # Temporarily adjust screen to draw on viz_surface
            old_screen = self.screen
            old_width = self.width
            old_height = self.height
            self.screen = viz_surface
            self.width = viz_surface.get_width()
            self.height = viz_surface.get_height()

            # Draw visualization
            if self.visual_mode == "bars":
                self.draw_bars()
            elif self.visual_mode == "circular":
                self.draw_circular()
            elif self.visual_mode == "wave":
                self.draw_wave()
            elif self.visual_mode == "mirror":
                self.draw_mirror()
            elif self.visual_mode == "particles":
                self.draw_particles()

            # Restore screen
            self.screen = old_screen
            self.width = old_width
            self.height = old_height

            # Blit visualization to main screen
            self.screen.blit(viz_surface, (self.sidebar_width, 0))

            # Draw UI on top
            self.draw_ui()

            # Update display
            pygame.display.flip()
            self.clock.tick(60)

        # Cleanup
        if self.audio_stream:
            self.audio_stream.stop_stream()
            self.audio_stream.close()
        self.pyaudio.terminate()
        pygame.quit()
        sys.exit()


def main():
    print("=" * 60)
    print("🎵  AUDIO SPECTRUM VISUALIZER - SPOTIFY STYLE  🎵")
    print("=" * 60)
    print("\n✨ Features:")
    print("  • Spotify-inspired dark theme with green accents")
    print("  • Interactive sidebar with library navigation")
    print("  • Bottom player bar with album art")
    print("  • Visual preset cards (Chill, Party, Intense, Retro)")
    print("  • Queue/Playlist panel")
    print("\n🎮 Controls:")
    print("  SPACE        - Play/Pause")
    print("  N / P        - Next/Previous Track")
    print("  L            - Cycle Loop (Off/One/All)")
    print("  S            - Toggle Shuffle")
    print("  M / C        - Change Mode/Color Scheme")
    print("  ↑ / ↓        - Adjust Sensitivity")
    print("  ← / →        - Seek Backward/Forward (10s)")
    print("  [ / ]        - Seek Backward/Forward (5s)")
    print("  TAB          - Toggle Queue Panel")
    print("  DEL/BKSP     - Remove Current Track")
    print("  Ctrl+R       - Clear Playlist")
    print("  F            - Add Music Files")
    print("  1-4          - Quick Presets")
    print("  ESC          - Quit")
    print("\n🖱️  Mouse:")
    print("  • Click preset cards to apply")
    print("  • Click progress bar to seek")
    print("  • Click/drag volume slider")
    print("  • Click play/pause/next/prev buttons")
    print("  • Click X on queue items to remove")
    print("\n🚀 Starting visualizer...")

    visualizer = AudioVisualizer()
    visualizer.run()


if __name__ == "__main__":
    main()
