-- Copyright (C) 2016 Chris Liebert
local wrapper = nil
local ffi = nil

function require_shared_library()
  wrapper = require "quick3dwrapper"
end

-- Determine whether platform is Windows / macOS
function isWindows()
  return package.config:sub(1,1) == "\\"
end

local function isMacOS()
  if isWindows() then return false end
  local p = io.popen("uname -s 2>/dev/null")
  if not p then return false end
  local out = p:read("*l") or ""
  p:close()
  return out == "Darwin"
end

local function exec_ok(cmd)
  local ok, _, code = os.execute(cmd)
  if type(ok) == "number" then
    return ok == 0
  end
  return ok == true and (code == nil or code == 0)
end

-- Generate the wrapper source and build the shared library
function build_wrapper(target_build, sqlite3)
  -- Build quick3d shared library / wrapper cleanly
  local make_cmd = "cargo build --lib"
  if sqlite3 then make_cmd = make_cmd .. " --features sqlite" end
  if target_build == "release" then make_cmd = make_cmd .. " --release" end
  if not exec_ok(make_cmd) then
    os.exit(2)
  end
end

function quick3d_relaunch_with_exported_unix_lib_path()
  -- Attempt to export the current directory to LD_LIBRARY_PATH on Unix systems
  local ld_lib_path_exported = os.getenv("QUICK3D_SHARED_LIBRARY_PATH_EXPORTED")
  if not (ld_lib_path_exported == nil) then
    if ld_lib_path_exported == "TRUE" then ld_lib_path_exported = true
    else ld_lib_path_exported = false end
  else
    ld_lib_path_exported = false
  end

  -- Generate command used to launch this file
  -- See https://www.lua.org/pil/1.4.html
  local i = 0
  local rerun_command = ""
  while not (arg[i] == nil) do
    rerun_command = arg[i] .. " " .. rerun_command
    i = i - 1
  end

  i=1
  while not (arg[i] == nil) do
    rerun_command = rerun_command .. arg[i] .. " "
    i = i + 1
  end

  -- Update LD_LIBRARY_PATH and QUICK3D_SHARED_LIBRARY_PATH_EXPORTED
  rerun_command = "export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:`pwd` && " .. rerun_command
  rerun_command = "export QUICK3D_SHARED_LIBRARY_PATH_EXPORTED=TRUE && " .. rerun_command
  
  if not ld_lib_path_exported then
    print(rerun_command)
    if not exec_ok(rerun_command) then
      print("Failed to set current directory in LD_LIBRARY_PATH")
    else
      os.exit(0)
    end
  end
end

-- Load the shared library
function quick3d_init(target_build, sqlite3)
  if pcall(require_shared_library) then
    print "Loaded shared library"
  else
    print "Unable to load shared libraries"
    -- On Unix systems, attempt to set LD_LIBRARY_PATH in order to find .so files
    if not isWindows() then
      print("Attempting to export LD_LIBRARY_PATH")
      quick3d_relaunch_with_exported_unix_lib_path()
      if not pcall(require_shared_library) then
        print "Unable to find shared libraries"
      else
        return wrapper
      end
    end

    -- Unable to load shared libraries, try to build the wrapper
    print ("Building " .. target_build .. " shared libraries")
    build_wrapper(target_build, sqlite3)
    -- try to load the shared library again
    if not pcall(require_shared_library) then
      print "Unable to load quick3dwrapper shared libraries"
      os.exit(2)
    end
  end
  return wrapper
end

function get_quick3d_target_path(target)
  if isWindows() then
    return "../../target/" .. target .. "/quick3d.dll"
  elseif isMacOS() then
    return "../../target/" .. target .. "/libquick3d.dylib"
  else
    return "../../target/" .. target .. "/libquick3d.so"
  end
end

function quick3d_init_luajitffi(target_build, sqlite3)
  if ffi == nil then ffi = require("ffi") end
  print("Using " .. target_build .. " " .. jit.version .. " FFI module")

  local quick3d_interface_file = io.open("../../quick3d.h", "r")
  if not quick3d_interface_file then
    error("Unable to load ../../quick3d.h")
  end
  local quick3d_interface_file_contents = quick3d_interface_file:read("*a")
  quick3d_interface_file:close()
  ffi.cdef(quick3d_interface_file_contents)
  -- LuaJIT doesn't require an additional wrapper library to access the quick3d shared library
  local quick3d_shared_lib_path = get_quick3d_target_path(target_build)
  local success
  success, wrapper = pcall(ffi.load, quick3d_shared_lib_path)
  if not success then
    local cargo_cmd = "cargo build --lib"
    
    if sqlite3 then
      cargo_cmd = cargo_cmd .. " --features sqlite"
    end
    if target_build == "release" then
      cargo_cmd = cargo_cmd .. " --release"
    end
    local make_cmd
    if isWindows() then
      make_cmd = "cd /d ..\\.. && " .. cargo_cmd
    else
      make_cmd = "cd ../.. && " .. cargo_cmd
    end
    print(make_cmd)
    if not exec_ok(make_cmd) then
      error("Unable to execute " .. make_cmd)
    end
    
    success, wrapper = pcall(ffi.load, quick3d_shared_lib_path)
    if not success then
      error("Unable to load LuaJIT FFI module")
    end
  end
  print("Loaded " .. quick3d_shared_lib_path)
  return wrapper
end

function append_shared_lib_ext(filename)
  if isWindows() then
    return filename .. ".dll"
  elseif isMacOS() then
    return filename .. ".dylib"
  else
    return filename .. ".so"
  end
end

function prepend_shared_lib_prefix(filename)
  if isWindows() then
    return filename
  else
    return "lib" .. filename
  end
end

-- Clean the shared library residual files
function quick3d_clean(target_build)  
  local quick3d_filename = append_shared_lib_ext("quick3d")
  -- filenames contains a list of files that will attempt to be deleted
  local filenames = {
    quick3d_filename,
    append_shared_lib_ext("quick3dwrapper"),
    append_shared_lib_ext("wrapper/quick3d"),
    "wrapper/quick3d.i",
  "wrapper/quick3d.h"
  }
  
  if isWindows() then
    table.insert(filenames, "wrapper/quick3d.lib")
    table.insert(filenames, "wrapper/sqlite3.lib")
    table.insert(filenames, "../../target/" .. target_build .. "/quick3d.lib")
  else
    quick3d_filename = prepend_shared_lib_prefix(quick3d_filename)
    table.insert(filenames, quick3d_filename)
    table.insert(filenames, "wrapper/" .. quick3d_filename)
  end

  if not exec_ok("cargo clean") then
    print("Unable to run cargo clean")
  end  

  local quick3d_clean_cmd = "cargo clean -p quick3d"
  if target_build == "release" then quick3d_clean_cmd = quick3d_clean_cmd .. " --release" end
  if not exec_ok("cd ../.. && " .. quick3d_clean_cmd) then
    print("Unable to clean quick3d build target")
    os.exit(3)
  else
    print("Executed " .. quick3d_clean_cmd .. " in ../..")
  end
  
  for i, filename in ipairs(filenames) do
    if os.remove(filename) then
      print("Removed "..filename)
    end
  end
end

function quick3d_read_console_buffer(console)
  local use_luajitffi = not(ffi == nil)
  local raw = wrapper.read_console_buffer(console)
  -- The LuaJIT FFI api must copy C strings with ffi.string and free the Rust buffer
  if use_luajitffi then
    if raw == nil then return "" end
    local text = ffi.string(raw)
    wrapper.free_console_buffer(raw)
    return text
  end
  return raw
end

-- Load LUA code from a string
function load_string(command)
  -- Load code in a way that supports multiple versions of LUA
  -- See http://stackoverflow.com/questions/9268954/lua-pass-context-into-loadstring
  
  if (setenv or setfenv) and loadstring then
    -- Lua 5.1/5.2
    local context = {}
    setmetatable(context, { __index = _G })
    context.string = string
    context.table = table
    local f = loadstring(command)
    if f == nil then return nil end
    -- The enviroment must be set in order to access the scripts global variables
    if setenv then
      setenv(f, context)
    elseif setfenv then
      setfenv(1, context)
    end
    return f
  else
    -- Lua >= 5.3
    local f = load(command, "function() " ..command .. " end", "t", _ENV)
    return f
  end
end

-- Ensure stdout is captured in all threads
-- This improves support on consoles such as msys
io.stdout:setvbuf 'no'

-- Evaluate an expression or function
function eval(command)
  local f = load_string(command)
  if f == nil then
    -- If f is nil, it could still be an expression in which case we return it and print the value 
    f = load_string("return " .. command)
    assert(f)
    local result = f()
    print("Expression returned " .. tostring(result))
  else
    -- Otherwise we just call the function
    local result = f()
    if result ~= nil then
      -- If the function returns a value, print it
      print("Function returned " .. tostring(result))
    end
  end
end

-- Camera object wrapper
Camera = {}
Camera.__index = Camera

function Camera.aim(self, x, y)
  self.struct = wrapper.camera_aim(self.struct, x, y)
end

function Camera.create(self, screen_width, screen_height)
  local camera = {}
  setmetatable(camera, Camera)
  camera.struct = wrapper.create_camera(screen_width, screen_height)
  return camera
end

function Camera.move_forward(self, amount)
  self.struct = wrapper.camera_move_forward(self.struct, amount)
end

function Camera.move_backward(self, amount)
  self.struct = wrapper.camera_move_backward(self.struct, amount)
end

function Camera.move_left(self, amount)
  self.struct = wrapper.camera_move_left(self.struct, amount)
end

function Camera.move_right(self, amount)
  self.struct = wrapper.camera_move_right(self.struct, amount)
end


-- Display object wrapper
Display = {}
Display.__index = Display

function Display.create(self, screen_width, screen_height, window_title)
  local display = {}
  setmetatable(display, Display)
  display.struct = wrapper.create_display(screen_width, screen_height, window_title)
  return display
end

function Display.create_hidden(self, screen_width, screen_height, window_title)
  local display = {}
  setmetatable(display, Display)
  display.struct = wrapper.create_hidden_display(screen_width, screen_height, window_title)
  return display
end

function Display.hide(self)
  wrapper.window_hide(self.struct)
end

function Display.show(self)
  wrapper.window_show(self.struct)
end

local window_hidden = false
function Display.toggle(self)
  if not window_hidden then
	self:hide()
	window_hidden = true
  else
	self:show()
	window_hidden = false
  end
end
-- Renderer object wrapper
Renderer = {}
Renderer.__index = Renderer

function Renderer.create_from_binary(self, bin_filename, display)
  local renderer = {}
  setmetatable(renderer, Renderer)
  renderer.struct = wrapper.create_renderer_from_binary(bin_filename, display.struct)
  return renderer
end

function Renderer.create_from_compressed_binary(self, bin_filename, display)
  local renderer = {}
  setmetatable(renderer, Renderer)
  renderer.struct = wrapper.create_renderer_from_compressed_binary(bin_filename, display.struct)
  return renderer
end

function Renderer.create_from_database(self, db_filename, display)
  local renderer = {}
  setmetatable(renderer, Renderer)
  local dbloader = wrapper.create_db_loader(db_filename)
  renderer.struct = wrapper.create_renderer_from_db_loader(dbloader, display.struct)
  wrapper.free_db_loader(dbloader)
  return renderer
end

function Renderer.render(self, shader, camera, display)
  wrapper.render(self.struct, shader.struct, camera.struct, display.struct)
end


-- Shader object wrapper
Shader = {}
Shader.__index = Shader

function Shader.create(self, name, db_filename, display)
  local shader = {}
  setmetatable(shader, Shader)
  local dbloader = wrapper.create_db_loader(db_filename)
  shader.struct = wrapper.get_shader_from_dbloader(name, dbloader, display.struct)
  wrapper.free_db_loader(dbloader)
  return shader
end

function Shader.default(self, display)
  local shader = {}
  setmetatable(shader, Shader)
  shader.struct = wrapper.shader_default(display.struct)
  return shader
end

-- EventBuffer object wrapper
EventBuffer = {}
EventBuffer.__index = EventBuffer

function EventBuffer.get(self, display)
  local events = {}
  setmetatable(events, EventBuffer)
  events.struct = wrapper.get_events(display.struct)
  return events
end

function EventBuffer.free(self)
  wrapper.free_events(self.struct)
end

function EventBuffer.display_closed(self)
  return wrapper.display_closed(self.struct)
end

function EventBuffer.empty(self)
  return wrapper.events_empty(self.struct)
end

function EventBuffer.print(self)
  wrapper.print_events(self.struct)
end

function EventBuffer.key_pressed(self, keycode)
  return wrapper.key_pressed(self.struct, keycode)
end

function EventBuffer.key_released(self, keycode)
  return wrapper.key_released(self.struct, keycode)
end

function EventBuffer.mouse_moved(self, keycode)
  local mouse = wrapper.mouse_moved(self.struct)
  local x, y = mouse.x, mouse.y
  wrapper.free_mouse(mouse)
  return x, y
end

function EventBuffer.mouse_pressed_left(self, keycode)
  return wrapper.mouse_pressed_left(self.struct)
end

function EventBuffer.mouse_pressed_right(self, keycode)
  return wrapper.mouse_pressed_right(self.struct)
end

function EventBuffer.mouse_released_left(self, keycode)
  return wrapper.mouse_released_left(self.struct)
end

function EventBuffer.mouse_released_right(self, keycode)
  return wrapper.mouse_released_right(self.struct)
end