const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = @import("../quirks.zig").inlineAssert;
const wuffs = @import("wuffs");
const terminal = @import("../terminal/main.zig");
const global = @import("../global.zig");

const Renderer = @import("../renderer.zig").Renderer;
const GraphicsAPI = Renderer.API;
const Texture = GraphicsAPI.Texture;
const CellSize = @import("size.zig").CellSize;
const Overlay = @import("Overlay.zig");

const log = std.log.scoped(.renderer_image);

/// Generic image rendering state for the renderer. This stores all
/// images and their placements and exposes only a limited public API
/// for adding images and placements and drawing them.
pub const State = struct {
    /// The full image state for the renderer that specifies what images
    /// need to be uploaded, pruned, etc.
    images: ImageMap,

    /// The placements for the Kitty image protocol.
    kitty_placements: std.ArrayListUnmanaged(Placement),

    /// The end index (exclusive) for placements that should be
    /// drawn below the background, below the text, etc.
    kitty_bg_end: u32,
    kitty_text_end: u32,

    /// True if there are any virtual placements. This needs to be known
    /// because virtual placements need to be recalculated more often
    /// on frame builds and are generally more expensive to handle.
    kitty_virtual: bool,

    /// Overlays
    overlay_placements: std.ArrayListUnmanaged(Placement),

    /// cmux fork: rows of scrollback rendered above the viewport (the top
    /// overscan band). Placement rows are viewport-relative while the image
    /// shader's scroll-offset translation is shared with the (band-shifted)
    /// cell grid, so placements shift down by this many rows to compensate.
    /// Set by the renderer alongside the scroll-offset uniform.
    top_overscan_rows: i32,

    /// CPU geometry of images actually encoded in the last submitted frame.
    /// Protected by the renderer draw mutex, like the placement list.
    submitted_hits: std.ArrayListUnmanaged(HitPlacement) = .empty,
    encoding_hits: std.ArrayListUnmanaged(HitPlacement) = .empty,
    tracking_hits: bool = false,
    submitted_view: HitView = .{},

    pub const Hit = extern struct {
        image_id: u32,
        image_generation: u64,
        is_formula: bool = false,
    };

    const HitPlacement = struct {
        placement: Placement,
        generation: u64,
    };

    pub const HitView = struct {
        cell: [2]f32 = .{ 0, 0 },
        padding: [2]f32 = .{ 0, 0 },
        screen: [2]f32 = .{ 0, 0 },
        scroll_offset: f32 = 0,
        top_overscan_rows: i32 = 0,
    };

    pub fn beginHitFrame(self: *State, alloc: Allocator) void {
        self.encoding_hits.clearRetainingCapacity();
        self.tracking_hits = true;
        self.encoding_hits.ensureTotalCapacity(alloc, self.kitty_placements.items.len) catch {
            self.tracking_hits = false;
        };
    }

    pub fn commitHitFrame(self: *State, view: HitView) void {
        std.mem.swap(std.ArrayListUnmanaged(HitPlacement), &self.submitted_hits, &self.encoding_hits);
        self.submitted_view = view;
    }

    /// Uses the shader's pixel transform, not the rounded grid rectangle.
    /// No allocation or terminal mutation is performed on the pointer path.
    pub fn imageAtPoint(self: *const State, x: f64, y: f64) ?Hit {
        const view = self.submitted_view;
        if (!std.math.isFinite(x) or !std.math.isFinite(y) or
            x < 0 or y < 0 or x >= view.screen[0] or y >= view.screen[1]) return null;
        var i = self.submitted_hits.items.len;
        while (i > 0) {
            i -= 1;
            const hit = self.submitted_hits.items[i];
            if (hit.placement.containsPoint(view, x, y)) return .{
                .image_id = switch (hit.placement.image_id) { .kitty, .formula => |id| id, .overlay => unreachable },
                .is_formula = hit.placement.image_id == .formula,
                .image_generation = hit.generation,
            };
        }
        return null;
    }

    pub const empty: State = .{
        .images = .empty,
        .kitty_placements = .empty,
        .kitty_bg_end = 0,
        .kitty_text_end = 0,
        .kitty_virtual = false,
        .overlay_placements = .empty,
        .top_overscan_rows = 0,
    };

    pub fn deinit(self: *State, alloc: Allocator) void {
        {
            var it = self.images.iterator();
            while (it.next()) |kv| kv.value_ptr.image.deinit(alloc);
            self.images.deinit(alloc);
        }
        self.kitty_placements.deinit(alloc);
        self.overlay_placements.deinit(alloc);
        self.submitted_hits.deinit(alloc);
        self.encoding_hits.deinit(alloc);
    }

    /// Upload any images to the GPU that need to be uploaded,
    /// and remove any images that are no longer needed on the GPU.
    ///
    /// If any uploads fail, they are ignored. The return value
    /// can be used to detect if upload was a total success (true)
    /// or not (false).
    pub fn upload(
        self: *State,
        alloc: Allocator,
        api: *GraphicsAPI,
    ) bool {
        var success: bool = true;
        var image_it = self.images.iterator();
        while (image_it.next()) |kv| {
            const img = &kv.value_ptr.image;
            if (img.isUnloading()) {
                img.deinit(alloc);
                self.images.removeByPtr(kv.key_ptr);
                continue;
            }

            if (img.isPending()) {
                img.upload(
                    alloc,
                    api,
                ) catch |err| {
                    log.warn("error uploading image to GPU err={}", .{err});
                    success = false;
                };
            }
        }

        return success;
    }

    pub const DrawPlacements = enum {
        kitty_below_bg,
        kitty_below_text,
        kitty_above_text,
        overlay,
    };

    /// Draw the given named set of placements.
    ///
    /// Any placements that have non-uploaded images are ignored. Any
    /// graphics API errors during drawing are also ignored.
    pub fn draw(
        self: *State,
        api: *GraphicsAPI,
        pipeline: GraphicsAPI.Pipeline,
        pass: *GraphicsAPI.RenderPass,
        placement_type: DrawPlacements,
    ) void {
        const placements: []const Placement = switch (placement_type) {
            .kitty_below_bg => self.kitty_placements.items[0..self.kitty_bg_end],
            .kitty_below_text => self.kitty_placements.items[self.kitty_bg_end..self.kitty_text_end],
            .kitty_above_text => self.kitty_placements.items[self.kitty_text_end..],
            .overlay => self.overlay_placements.items,
        };

        for (placements) |p| {
            // Look up the image
            const image = self.images.get(p.image_id) orelse {
                log.warn("image not found for placement image_id={}", .{p.image_id});
                continue;
            };

            // Get the texture
            const texture = switch (image.image) {
                .ready,
                .unload_ready,
                => |t| t,
                else => {
                    log.warn("image not ready for placement image_id={}", .{p.image_id});
                    continue;
                },
            };

            // Create our vertex buffer, which is always exactly one item.
            // future(mitchellh): we can group rendering multiple instances of a single image
            var buf = GraphicsAPI.Buffer(GraphicsAPI.shaders.Image).initFill(
                api.imageBufferOptions(),
                &.{.{
                    .grid_pos = .{
                        @as(f32, @floatFromInt(p.x)),
                        @as(f32, @floatFromInt(p.y + self.top_overscan_rows)),
                    },

                    .cell_offset = .{
                        @as(f32, @floatFromInt(p.cell_offset_x)),
                        @as(f32, @floatFromInt(p.cell_offset_y)),
                    },

                    .source_rect = .{
                        @as(f32, @floatFromInt(p.source_x)),
                        @as(f32, @floatFromInt(p.source_y)),
                        @as(f32, @floatFromInt(p.source_width)),
                        @as(f32, @floatFromInt(p.source_height)),
                    },

                    .dest_size = .{
                        @as(f32, @floatFromInt(p.width)),
                        @as(f32, @floatFromInt(p.height)),
                    },
                    .tint = p.tint,
                }},
            ) catch |err| {
                log.warn("error creating image vertex buffer err={}", .{err});
                continue;
            };
            defer buf.deinit();

            pass.step(.{
                .pipeline = pipeline,
                .buffers = &.{buf.buffer},
                .textures = &.{texture},
                .draw = .{
                    .type = .triangle_strip,
                    .vertex_count = 4,
                },
            });
            if (self.tracking_hits and p.image_id != .overlay) {
                self.encoding_hits.appendAssumeCapacity(.{
                    .placement = p,
                    .generation = image.generation,
                });
            }
        }
    }

    /// Update our overlay state. Null value deletes any existing overlay.
    pub fn overlayUpdate(
        self: *State,
        alloc: Allocator,
        overlay_: ?Overlay,
    ) !void {
        const overlay = overlay_ orelse {
            // If we don't have an overlay, remove any existing one.
            if (self.images.getPtr(.overlay)) |data| {
                data.image.markForUnload();
            }
            return;
        };

        // Overlays are always considered new content, so we take a
        // fresh generation stamp to force replacing any existing one.
        const generation = terminal.kitty.graphics.nextGeneration(global.io());

        // Ensure we have space for our overlay placement. Do this before
        // we upload our image so we don't have to deal with cleaning
        // that up.
        self.overlay_placements.clearRetainingCapacity();
        try self.overlay_placements.ensureUnusedCapacity(alloc, 1);

        // Setup our image.
        const pending = overlay.pendingImage();
        try self.prepImage(
            alloc,
            .overlay,
            generation,
            pending,
        );
        errdefer comptime unreachable;

        // Setup our placement
        self.overlay_placements.appendAssumeCapacity(.{
            .image_id = .overlay,
            .x = 0,
            .y = 0,
            .z = 0,
            .width = pending.width,
            .height = pending.height,
            .cell_offset_x = 0,
            .cell_offset_y = 0,
            .source_x = 0,
            .source_y = 0,
            .source_width = pending.width,
            .source_height = pending.height,
        });
    }

    /// Returns true if the Kitty graphics state requires an update based
    /// on the terminal state and our internal state.
    ///
    /// This does not read/write state used by drawing.
    pub fn kittyRequiresUpdate(
        self: *const State,
        t: *const terminal.Terminal,
    ) bool {
        // If the terminal kitty image state is dirty, we must update.
        if (t.screens.active.kitty_images.dirty or t.formula_images.images.count() != 0) return true;

        // If we have any virtual references, we must also rebuild our
        // kitty state on every frame because any cell change can move
        // an image. If the virtual placements were removed, this will
        // be set to false on the next update.
        if (self.kitty_virtual) return true;

        return false;
    }

    /// Update the Kitty graphics state from the terminal.
    ///
    /// This reads/writes state used by drawing.
    pub fn kittyUpdate(
        self: *State,
        alloc: Allocator,
        t: *const terminal.Terminal,
        cell_size: CellSize,
        frame: FormulaFrame,
    ) void {
        const storage = &t.screens.active.kitty_images;
        defer storage.dirty = false;

        // We always clear our previous placements no matter what because
        // we rebuild them from scratch.
        self.kitty_placements.clearRetainingCapacity();
        self.kitty_virtual = t.formula_images.images.count() != 0;

        // Go through our known images and if there are any that are no longer
        // in use then mark them to be freed.
        //
        // This never conflicts with the below because a placement can't
        // reference an image that doesn't exist.
        {
            var it = self.images.iterator();
            while (it.next()) |kv| {
                switch (kv.key_ptr.*) {
                    // We're only looking at Kitty images
                    .kitty => |id| if (storage.imageById(id) == null) {
                        kv.value_ptr.image.markForUnload();
                    },

                    .formula => kv.value_ptr.image.markForUnload(),
                    .overlay => {},
                }
            }
        }

        // The top-left and bottom-right corners of our viewport in screen
        // points. This lets us determine offsets and containment of placements.
        const top = t.screens.active.pages.getTopLeft(.viewport);
        const bot = t.screens.active.pages.getBottomRight(.viewport).?;
        const top_y = t.screens.active.pages.pointFromPin(.screen, top).?.screen.y;
        const bot_y = t.screens.active.pages.pointFromPin(.screen, bot).?.screen.y;

        // Go through the placements and ensure the image is
        // on the GPU or else is ready to be sent to the GPU.
        var it = storage.placements.iterator();
        while (it.next()) |kv| {
            const p = kv.value_ptr;

            // Special logic based on location
            switch (p.location) {
                .pin => {},
                .virtual => {
                    // We need to mark virtual placements on our renderer so that
                    // we know to rebuild in more scenarios since cell changes can
                    // now trigger placement changes.
                    self.kitty_virtual = true;

                    // We also continue out because virtual placements are
                    // only triggered by the unicode placeholder, not by the
                    // placement itself.
                    continue;
                },
            }

            // Get the image for the placement
            const image = storage.imageById(kv.key_ptr.image_id) orelse {
                log.warn(
                    "missing image for placement, ignoring image_id={}",
                    .{kv.key_ptr.image_id},
                );
                continue;
            };

            self.prepKittyPlacement(
                alloc,
                t,
                top_y,
                bot_y,
                &image,
                p,
            ) catch |err| {
                // For errors we log and continue. We try to place
                // other placements even if one fails.
                log.warn("error preparing kitty placement err={}", .{err});
            };
        }

        // If we have virtual placements then we need to scan for placeholders.
        if (self.kitty_virtual) {
            const first = top.up(frame.above) orelse top;
            const last = bot.down(frame.below) orelse bot;
            var v_it = terminal.kitty.graphics.unicode.placementIterator(first, last);
            while (v_it.next()) |virtual_p| {
                self.prepKittyVirtualPlacement(
                    alloc,
                    t,
                    &virtual_p,
                    cell_size,
                    frame,
                    top_y,
                ) catch |err| {
                    // For errors we log and continue. We try to place
                    // other placements even if one fails.
                    log.warn("error preparing kitty placement err={}", .{err});
                };
            }
        }

        // Sort the placements by their Z value.
        std.mem.sortUnstable(
            Placement,
            self.kitty_placements.items,
            {},
            struct {
                fn lessThan(
                    ctx: void,
                    lhs: Placement,
                    rhs: Placement,
                ) bool {
                    _ = ctx;
                    return lhs.z < rhs.z or
                        (lhs.z == rhs.z and lhs.image_id.zLessThan(rhs.image_id));
                }
            }.lessThan,
        );

        // Find our indices. The values are sorted by z so we can
        // find the first placement out of bounds to find the limits.
        const bg_limit = std.math.minInt(i32) / 2;
        var bg_end: ?u32 = null;
        var text_end: ?u32 = null;
        for (self.kitty_placements.items, 0..) |p, i| {
            if (bg_end == null and p.z >= bg_limit) bg_end = @intCast(i);
            if (text_end == null and p.z >= 0) text_end = @intCast(i);
        }

        // If we didn't see any images with a z > the bg limit,
        // then our bg end is the end of our placement list.
        self.kitty_bg_end =
            bg_end orelse @intCast(self.kitty_placements.items.len);
        // Same idea for the image_text_end.
        self.kitty_text_end =
            text_end orelse @intCast(self.kitty_placements.items.len);
    }

    const PrepImageError = error{
        OutOfMemory,
        ImageConversionError,
    };

    /// Get the viewport-relative position for this
    /// placement and add it to the placements list.
    fn prepKittyPlacement(
        self: *State,
        alloc: Allocator,
        t: *const terminal.Terminal,
        top_y: u32,
        bot_y: u32,
        image: *const terminal.kitty.graphics.Image,
        p: *const terminal.kitty.graphics.ImageStorage.Placement,
    ) PrepImageError!void {
        // Get the rect for the placement. If this placement doesn't have
        // a rect then its virtual or something so skip it.
        const rect = p.rect(image.*, t) orelse return;

        // This is expensive but necessary.
        const img_top_y = t.screens.active.pages.pointFromPin(.screen, rect.top_left).?.screen.y;
        const img_bot_y = t.screens.active.pages.pointFromPin(.screen, rect.bottom_right).?.screen.y;

        // If the selection isn't within our viewport then skip it.
        if (img_top_y > bot_y) return;
        if (img_bot_y < top_y) return;

        // We need to prep this image for upload if it isn't in the
        // cache OR it is in the cache but the transmit time doesn't
        // match meaning this image is different.
        try self.prepKittyImage(alloc, .{ .kitty = image.id }, image);

        // Calculate the dimensions of our image, taking in to
        // account the rows / columns specified by the placement.
        const dest_size = p.pixelSize(image.*, t);

        // Calculate the source rectangle
        const source_x = @min(image.width, p.source_x);
        const source_y = @min(image.height, p.source_y);
        const source_width = if (p.source_width > 0)
            @min(image.width - source_x, p.source_width)
        else
            image.width;
        const source_height = if (p.source_height > 0)
            @min(image.height - source_y, p.source_height)
        else
            image.height;

        // Get the viewport-relative Y position of the placement.
        const y_pos: i32 = @as(i32, @intCast(img_top_y)) - @as(i32, @intCast(top_y));

        // Accumulate the placement
        if (dest_size.width > 0 and dest_size.height > 0) {
            try self.kitty_placements.append(alloc, .{
                .image_id = .{ .kitty = image.id },
                .x = @intCast(rect.top_left.x),
                .y = y_pos,
                .z = p.z,
                .width = dest_size.width,
                .height = dest_size.height,
                .cell_offset_x = p.x_offset,
                .cell_offset_y = p.y_offset,
                .source_x = source_x,
                .source_y = source_y,
                .source_width = source_width,
                .source_height = source_height,
            });
        }
    }

    fn prepKittyVirtualPlacement(
        self: *State,
        alloc: Allocator,
        t: *const terminal.Terminal,
        p: *const terminal.kitty.graphics.unicode.Placement,
        cell_size: CellSize,
        frame: FormulaFrame,
        top_y: u32,
    ) PrepImageError!void {
        const storage = if (p.formula) &t.formula_images else &t.screens.active.kitty_images;
        const image = storage.imageById(p.image_id) orelse {
            log.warn(
                "missing image for virtual placement, ignoring image_id={}",
                .{p.image_id},
            );
            return;
        };

        const rp = p.renderPlacement(
            storage,
            &image,
            cell_size.width,
            cell_size.height,
        ) catch |err| {
            log.warn("error rendering virtual placement err={}", .{err});
            return;
        };

        // If our placement is zero sized then we don't do anything.
        if (rp.dest_width == 0 or rp.dest_height == 0) return;

        const pages = &t.screens.active.pages;
        const y: i32 = if (pages.pointFromPin(.viewport, rp.top_left)) |point| @intCast(point.viewport.y) else
            @as(i32, @intCast(pages.pointFromPin(.screen, rp.top_left).?.screen.y)) - @as(i32, @intCast(top_y));
        const id: Id = if (p.formula) .{ .formula = image.id } else .{ .kitty = image.id };
        const tint: [4]u8 = if (p.formula) tint: {
            const cell = p.pin.rowAndCell().cell;
            const style = p.pin.style(cell);
            if (style.flags.invisible) return;
            const palette = &t.colors.palette.current;
            const color = if (style.flags.inverse) style.bg(cell, palette) orelse frame.bg else
                style.fg(.{ .default = frame.fg, .palette = palette, .bold = frame.bold });
            break :tint .{ color.r, color.g, color.b, if (style.flags.faint) frame.faint else 255 };
        } else .{ 255, 255, 255, 255 };
        // Active placements cancel the pending prune. Offscreen textures are
        // dropped at upload; their immutable mask remains in the terminal.
        if (p.formula) if (self.images.getPtr(id)) |entry| entry.image.cancelUnload();

        // Prepare the image for the GPU and store the placement.
        try self.prepKittyImage(alloc, id, &image);
        try self.kitty_placements.append(alloc, .{
            .image_id = id,
            .tint = tint,
            .x = @intCast(rp.top_left.x),
            .y = y,
            .z = -1,
            .width = rp.dest_width,
            .height = rp.dest_height,
            .cell_offset_x = rp.offset_x,
            .cell_offset_y = rp.offset_y,
            .source_x = rp.source_x,
            .source_y = rp.source_y,
            .source_width = rp.source_width,
            .source_height = rp.source_height,
        });
    }

    /// Prepare an image for upload to the GPU.
    fn prepImage(
        self: *State,
        alloc: Allocator,
        id: Id,
        generation: u64,
        pending: Image.Pending,
    ) PrepImageError!void {
        // If this image exists and its generation is the same it is the
        // identical image so we don't need to send it to the GPU.
        const gop = try self.images.getOrPut(alloc, id);
        if (gop.found_existing and
            gop.value_ptr.generation == generation)
        {
            return;
        }

        // Copy the data so we own it.
        const data = if (alloc.dupe(
            u8,
            pending.dataSlice(),
        )) |v| v else |_| {
            if (!gop.found_existing) {
                // If this is a new entry we can just remove it since it
                // was never sent to the GPU.
                _ = self.images.remove(id);
            } else {
                // If this was an existing entry, it is invalid and
                // we must unload it.
                gop.value_ptr.image.markForUnload();
            }

            return error.OutOfMemory;
        };
        // Note: we don't need to errdefer free the data because it is
        // put into the map immediately below and our errdefer to
        // handle our map state will fix this up.

        // Store it in the map
        const new_image: Image = .{
            .pending = .{
                .width = pending.width,
                .height = pending.height,
                .pixel_format = pending.pixel_format,
                .data = data.ptr,
            },
        };
        if (!gop.found_existing) {
            gop.value_ptr.* = .{
                .image = new_image,
                .generation = 0,
            };
        } else {
            gop.value_ptr.image.markForReplace(
                alloc,
                new_image,
            );
        }

        // If any error happens, we unload the image and it is invalid.
        errdefer gop.value_ptr.image.markForUnload();

        gop.value_ptr.image.prepForUpload(alloc) catch |err| {
            log.warn("error preparing image for upload err={}", .{err});
            return error.ImageConversionError;
        };
        gop.value_ptr.generation = generation;
    }

    /// Prepare the provided Kitty image for upload to the GPU by copying its
    /// data with our allocator and setting it to the pending state.
    fn prepKittyImage(
        self: *State,
        alloc: Allocator,
        id: Id,
        image: *const terminal.kitty.graphics.Image,
    ) PrepImageError!void {
        try self.prepImage(
            alloc,
            id,
            image.generation,
            .{
                .width = image.width,
                .height = image.height,
                .pixel_format = switch (image.format) {
                    .gray => .gray,
                    .gray_alpha => .gray_alpha,
                    .rgb => .rgb,
                    .rgba => .rgba,
                    .png => unreachable, // should be decoded by now
                },

                // constCasts are always gross but this one is safe is because
                // the data is only read from here and copied into its own
                // buffer.
                .data = @constCast(image.data.ptr),
            },
        );
    }
};

pub const FormulaFrame = struct {
    fg: terminal.color.RGB = .{ .r = 255, .g = 255, .b = 255 },
    bg: terminal.color.RGB = .{ .r = 0, .g = 0, .b = 0 },
    bold: ?terminal.Style.BoldColor = null,
    faint: u8 = 128,
    above: usize = 0,
    below: usize = 0,
};

/// Represents a single image placement on the grid.
/// A placement is a request to render an instance of an image.
pub const Placement = struct {
    /// The image being rendered. This MUST be in the image map.
    image_id: Id,
    tint: [4]u8 = .{ 255, 255, 255, 255 },

    /// The grid x/y where this placement is located.
    x: i32,
    y: i32,
    z: i32,

    /// The width/height of the placed image.
    width: u32,
    height: u32,

    /// The offset in pixels from the top left of the cell.
    /// This is clamped to the size of a cell.
    cell_offset_x: u32,
    cell_offset_y: u32,

    /// The source rectangle of the placement.
    source_x: u32,
    source_y: u32,
    source_width: u32,
    source_height: u32,

    fn containsPoint(self: Placement, view: State.HitView, x: f64, y: f64) bool {
        const left = view.cell[0] * @as(f32, @floatFromInt(self.x)) +
            @as(f32, @floatFromInt(self.cell_offset_x)) + view.padding[0];
        const top = view.cell[1] * @as(f32, @floatFromInt(self.y + view.top_overscan_rows)) +
            @as(f32, @floatFromInt(self.cell_offset_y)) - view.scroll_offset + view.padding[1];
        return x >= left and y >= top and
            x < left + @as(f32, @floatFromInt(self.width)) and
            y < top + @as(f32, @floatFromInt(self.height));
    }
};

/// Image identifier used to store and lookup images.
///
/// This is tagged by different image types to make it easier to
/// store different kinds of images in the same map without having
/// to worry about ID collisions.
pub const Id = union(enum) {
    /// Image sent to the terminal state via the kitty graphics protocol.
    /// The value is the ID assigned by the terminal.
    kitty: u32,
    formula: u32,

    /// Debug overlay. This is always composited down to a single
    /// image for now. In the future we can support layers here if we want.
    overlay,

    /// Z-ordering tie-breaker for images with the same z value.
    pub fn zLessThan(lhs: Id, rhs: Id) bool {
        // If our tags aren't the same, we sort by tag.
        if (std.meta.activeTag(lhs) != std.meta.activeTag(rhs)) {
            return @intFromEnum(std.meta.activeTag(lhs)) < @intFromEnum(std.meta.activeTag(rhs));
        }

        switch (lhs) {
            .kitty => |lhs_id| {
                const rhs_id = rhs.kitty;
                return lhs_id < rhs_id;
            },

            .formula => |id| return id < rhs.formula,
            // No sensical ordering
            .overlay => return false,
        }
    }
};

/// The map used for storing images.
pub const ImageMap = std.AutoHashMapUnmanaged(Id, struct {
    image: Image,

    /// The generation of the terminal image this was created from
    /// (see terminal.kitty.graphics.Image.generation). Used to detect
    /// staleness: a differing generation for the same ID means the
    /// contents changed and the texture must be replaced. Zero is
    /// never a valid stored generation so it marks "not yet uploaded".
    generation: u64,
});

/// The state for a single image that is to be rendered.
pub const Image = union(enum) {
    /// The image data is pending upload to the GPU.
    ///
    /// This data is owned by this union so it must be freed once uploaded.
    pending: Pending,

    /// This is the same as the pending states but there is
    /// a texture already allocated that we want to replace.
    replace: Replace,

    /// The image is uploaded and ready to be used.
    ready: Texture,

    /// The image isn't uploaded yet but is scheduled to be unloaded.
    unload_pending: Pending,
    /// The image is uploaded and is scheduled to be unloaded.
    unload_ready: Texture,
    /// The image is uploaded and scheduled to be replaced
    /// with new data, but it's also scheduled to be unloaded.
    unload_replace: Replace,

    pub const Replace = struct {
        texture: Texture,
        pending: Pending,
    };

    /// Pending image data that needs to be uploaded to the GPU.
    pub const Pending = struct {
        height: u32,
        width: u32,
        pixel_format: PixelFormat,

        /// Data is always expected to be (width * height * bpp).
        data: [*]u8,

        pub fn dataSlice(self: Pending) []u8 {
            return self.data[0..self.len()];
        }

        pub fn len(self: Pending) usize {
            return self.width * self.height * self.pixel_format.bpp();
        }

        pub const PixelFormat = enum {
            /// 1 byte per pixel grayscale.
            gray,
            /// 2 bytes per pixel grayscale + alpha.
            gray_alpha,
            /// 3 bytes per pixel RGB.
            rgb,
            /// 3 bytes per pixel BGR.
            bgr,
            /// 4 byte per pixel RGBA.
            rgba,
            /// 4 byte per pixel BGRA.
            bgra,

            /// Get bytes per pixel for this format.
            pub inline fn bpp(self: PixelFormat) usize {
                return switch (self) {
                    .gray => 1,
                    .gray_alpha => 2,
                    .rgb => 3,
                    .bgr => 3,
                    .rgba => 4,
                    .bgra => 4,
                };
            }
        };
    };

    pub fn deinit(self: Image, alloc: Allocator) void {
        switch (self) {
            .pending,
            .unload_pending,
            => |p| alloc.free(p.dataSlice()),

            .replace, .unload_replace => |r| {
                alloc.free(r.pending.dataSlice());
                r.texture.deinit();
            },

            .ready,
            .unload_ready,
            => |t| t.deinit(),
        }
    }

    /// Mark this image for unload whatever state it is in.
    pub fn markForUnload(self: *Image) void {
        self.* = switch (self.*) {
            .unload_pending,
            .unload_replace,
            .unload_ready,
            => return,

            .ready => |t| .{ .unload_ready = t },
            .pending => |p| .{ .unload_pending = p },
            .replace => |r| .{ .unload_replace = r },
        };
    }

    fn cancelUnload(self: *Image) void {
        self.* = switch (self.*) {
            .unload_ready => |t| .{ .ready = t },
            .unload_pending => |p| .{ .pending = p },
            .unload_replace => |r| .{ .replace = r },
            else => return,
        };
    }

    /// Mark the current image to be replaced with a pending one. This will
    /// attempt to update the existing texture if we have one, otherwise it
    /// will act like a new upload.
    pub fn markForReplace(self: *Image, alloc: Allocator, img: Image) void {
        assert(img.isPending());

        // If we have pending data right now, free it.
        if (self.getPending()) |p| {
            alloc.free(p.dataSlice());
        }
        // If we have an existing texture, use it in the replace.
        if (self.getTexture()) |t| {
            self.* = .{ .replace = .{
                .texture = t,
                .pending = img.getPending().?,
            } };
            return;
        }
        // Otherwise we just become a pending image.
        self.* = .{ .pending = img.getPending().? };
    }

    /// Returns true if this image is pending upload.
    pub fn isPending(self: Image) bool {
        return self.getPending() != null;
    }

    /// Returns true if this image has an associated texture.
    pub fn hasTexture(self: Image) bool {
        return self.getTexture() != null;
    }

    /// Returns true if this image is marked for unload.
    pub fn isUnloading(self: Image) bool {
        return switch (self) {
            .unload_pending,
            .unload_replace,
            .unload_ready,
            => true,

            .pending,
            .replace,
            .ready,
            => false,
        };
    }

    /// Converts the image data to a format that can be uploaded to the GPU.
    /// If the data is already in a format that can be uploaded, this is a
    /// no-op.
    fn convert(self: *Image, alloc: Allocator) wuffs.Error!void {
        const p = self.getPendingPointer().?;
        // As things stand, we currently convert all images to RGBA before
        // uploading to the GPU. This just makes things easier. In the future
        // we may want to support other formats.
        if (p.pixel_format == .rgba) return;
        // If the pending data isn't RGBA we'll need to swizzle it.
        const data = p.dataSlice();
        const rgba = try switch (p.pixel_format) {
            .gray => wuffs.swizzle.gToRgba(alloc, data),
            .gray_alpha => wuffs.swizzle.gaToRgba(alloc, data),
            .rgb => wuffs.swizzle.rgbToRgba(alloc, data),
            .bgr => wuffs.swizzle.bgrToRgba(alloc, data),
            .rgba => unreachable,
            .bgra => wuffs.swizzle.bgraToRgba(alloc, data),
        };
        alloc.free(data);
        p.data = rgba.ptr;
        p.pixel_format = .rgba;
    }

    /// Prepare the pending image data for upload to the GPU.
    /// This doesn't need GPU access so is safe to call any time.
    fn prepForUpload(self: *Image, alloc: Allocator) wuffs.Error!void {
        assert(self.isPending());
        try self.convert(alloc);
    }

    /// Upload the pending image to the GPU and change the state of this
    /// image to ready.
    pub fn upload(
        self: *Image,
        alloc: Allocator,
        api: *const GraphicsAPI,
    ) (wuffs.Error || error{
        /// Texture creation failed, usually a GPU memory issue.
        UploadFailed,
    })!void {
        assert(self.isPending());

        // No error recover is required after this call because it just
        // converts in place and is idempotent.
        try self.prepForUpload(alloc);

        // Get our pending info
        const p = self.getPending().?;

        // Create our texture
        const texture = Texture.init(
            api.imageTextureOptions(.rgba, true),
            @intCast(p.width),
            @intCast(p.height),
            p.dataSlice(),
        ) catch return error.UploadFailed;
        errdefer comptime unreachable;

        // Uploaded. We can now clear our data and change our state.
        //
        // NOTE: For the `replace` state, this will free the old texture.
        //       We don't currently actually replace the existing texture
        //       in-place but that is an optimization we can do later.
        self.deinit(alloc);
        self.* = .{ .ready = texture };
    }

    /// Returns any pending image data for this image that requires upload.
    ///
    /// If there is no pending data to upload, returns null.
    fn getPending(self: Image) ?Pending {
        return switch (self) {
            .pending,
            .unload_pending,
            => |p| p,

            .replace,
            .unload_replace,
            => |r| r.pending,

            else => null,
        };
    }

    /// Returns the texture for this image.
    ///
    /// If there is no texture for it yet, returns null.
    fn getTexture(self: Image) ?Texture {
        return switch (self) {
            .ready,
            .unload_ready,
            => |t| t,

            .replace,
            .unload_replace,
            => |r| r.texture,

            else => null,
        };
    }

    // Same as getPending but returns a pointer instead of a copy.
    fn getPendingPointer(self: *Image) ?*Pending {
        return switch (self.*) {
            .pending => return &self.pending,
            .unload_pending => return &self.unload_pending,

            .replace => return &self.replace.pending,
            .unload_replace => return &self.unload_replace.pending,

            else => null,
        };
    }
};

test "kitty hit geometry uses cropped pixels, offsets and fractional scroll" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const io = testing.io;
    var t = try terminal.Terminal.init(io, alloc, .{ .cols = 10, .rows = 4 });
    defer t.deinit(alloc);
    t.width_px = 100;
    t.height_px = 80;
    const storage = &t.screens.active.kitty_images;
    try storage.addImage(io, alloc, t.screens.active, .{
        .id = 1,
        .width = 4,
        .height = 2,
        .data = try alloc.dupe(u8, &([_]u8{255} ** 24)),
    });
    try storage.addPlacement(io, alloc, t.screens.active, 1, 1, .{
        .location = .{ .pin = try t.screens.active.pages.trackPin(
            t.screens.active.pages.pin(.{ .active = .{ .x = 2, .y = 1 } }).?,
        ) },
        .source_x = 1,
        .source_y = 1,
        .source_width = 2,
        .source_height = 1,
        .x_offset = 3,
        .y_offset = 5,
    });
    var state: State = .empty;
    defer state.deinit(alloc);
    state.kittyUpdate(alloc, &t, .{ .width = 10, .height = 20 }, .{});
    try testing.expectEqual(1, state.kitty_placements.items.len);
    const p = state.kitty_placements.items[0];
    const view: State.HitView = .{
        .cell = .{ 10, 20 },
        .padding = .{ 6, 4 },
        .screen = .{ 112, 88 },
        .scroll_offset = 47.5,
        .top_overscan_rows = 2,
    };
    try testing.expect(!p.containsPoint(view, 28.99, 21.5));
    try testing.expect(!p.containsPoint(view, 29, 21.49));
    try testing.expect(p.containsPoint(view, 29, 21.5));
    try testing.expect(p.containsPoint(view, 30.99, 22.49));
    try testing.expect(!p.containsPoint(view, 31, 21.5));
    try testing.expect(!p.containsPoint(view, 29, 22.5));
}

test "kitty hit geometry excludes unicode virtual letterboxing" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const io = testing.io;
    var t = try terminal.Terminal.init(io, alloc, .{ .cols = 10, .rows = 4 });
    defer t.deinit(alloc);
    t.width_px = 100;
    t.height_px = 80;
    t.modes.set(.grapheme_cluster, true);
    const storage = &t.screens.active.kitty_images;
    try storage.addImage(io, alloc, t.screens.active, .{
        .id = 42,
        .width = 4,
        .height = 2,
        .data = try alloc.dupe(u8, &([_]u8{255} ** 24)),
    });
    try storage.addPlacement(io, alloc, t.screens.active, 42, 0, .{
        .location = .{ .virtual = {} },
        .columns = 2,
        .rows = 2,
    });
    try t.setAttribute(.{ .@"256_fg" = 42 });
    try t.printString("\u{10EEEE}\u{0305}\u{0305}\u{10EEEE}\u{0305}\u{030D}");
    var state: State = .empty;
    defer state.deinit(alloc);
    state.kittyUpdate(alloc, &t, .{ .width = 10, .height = 20 }, .{});
    try testing.expectEqual(1, state.kitty_placements.items.len);
    const p = state.kitty_placements.items[0];
    const view: State.HitView = .{ .cell = .{ 10, 20 } };
    try testing.expect(!p.containsPoint(view, 0, 14.99));
    try testing.expect(p.containsPoint(view, 0, 15));
    try testing.expect(p.containsPoint(view, 19.99, 19.99));
    try testing.expect(!p.containsPoint(view, 20, 15));
    try testing.expect(!p.containsPoint(view, 0, 20));
}

test "submitted kitty hits preserve draw order and clip partial viewport" {
    const testing = std.testing;
    const alloc = testing.allocator;
    var state: State = .empty;
    defer state.deinit(alloc);
    const p: Placement = .{
        .image_id = .{ .kitty = 1 },
        .x = 0,
        .y = -1,
        .z = 0,
        .width = 20,
        .height = 40,
        .cell_offset_x = 0,
        .cell_offset_y = 0,
        .source_x = 0,
        .source_y = 0,
        .source_width = 20,
        .source_height = 40,
    };
    try state.submitted_hits.append(alloc, .{ .placement = p, .generation = 7 });
    var above = p;
    above.image_id = .{ .kitty = 2 };
    try state.submitted_hits.append(alloc, .{ .placement = above, .generation = 8 });
    state.submitted_view = .{ .cell = .{ 10, 20 }, .screen = .{ 100, 80 } };
    try testing.expectEqual(State.Hit{ .image_id = 2, .image_generation = 8 }, state.imageAtPoint(0, 0).?);
    try testing.expect(state.imageAtPoint(0, -0.01) == null);
    try testing.expect(state.imageAtPoint(0, 20) == null);
    try testing.expect(state.imageAtPoint(std.math.nan(f64), 0) == null);
    // Preparing or discarding a new frame must not change the submitted hit.
    state.beginHitFrame(alloc);
    state.kitty_placements.clearRetainingCapacity();
    try testing.expectEqual(State.Hit{ .image_id = 2, .image_generation = 8 }, state.imageAtPoint(0, 0).?);
    state.commitHitFrame(state.submitted_view);
    try testing.expect(state.imageAtPoint(0, 0) == null);
}

test "formula survives PTY image deletes and leaving the viewport" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const io = testing.io;
    var t = try terminal.Terminal.init(io, alloc, .{ .cols = 10, .rows = 2 });
    defer t.deinit(alloc);
    t.modes.set(.grapheme_cluster, true);
    const id = 0x5a000001;
    const store = &t.formula_images;
    try store.addImage(io, alloc, t.screens.active, .{ .id = id, .width = 1, .height = 2, .format = .rgba, .data = try alloc.dupe(u8, &([_]u8{255} ** 8)) });
    try store.addPlacement(io, alloc, t.screens.active, id, 1, .{ .location = .virtual, .columns = 1, .rows = 1 });
    try t.printString("\u{10eeee}\u{305}\u{305}\u{73a}\u{e0105}\u{e010a}\u{e0100}\u{e0100}\u{e0100}\u{e0100}\u{e0100}\u{e0101}");
    var state: State = .empty;
    defer state.deinit(alloc);
    const cells: CellSize = .{ .width = 10, .height = 20 };
    state.kittyUpdate(alloc, &t, cells, .{ .fg = .{ .r = 42, .g = 73, .b = 160 } });
    try testing.expectEqual(@as(usize, 1), state.kitty_placements.items.len);
    try testing.expectEqual(Id{ .formula = id }, state.kitty_placements.items[0].image_id);
    try testing.expectEqual([4]u8{ 42, 73, 160, 255 }, state.kitty_placements.items[0].tint);
    var stream = t.vtStream();
    defer stream.deinit();
    stream.nextSlice("\x1b_Ga=d,d=A\x1b\\\r\n1\r\n2\r\n3");
    state.kittyUpdate(alloc, &t, cells, .{});
    try testing.expectEqual(@as(usize, 0), state.kitty_placements.items.len);
    const key: Id = .{ .formula = id };
    try testing.expect(state.images.get(key).?.image.isUnloading());
    // Model a completed offscreen texture unload without a graphics device.
    state.images.fetchRemove(key).?.value.image.deinit(alloc);
    t.scrollViewport(.top);
    state.kittyUpdate(alloc, &t, cells, .{});
    try testing.expectEqual(@as(usize, 1), state.kitty_placements.items.len);
    try testing.expect(state.images.get(key).?.image.isPending());
}
