//! Windows plumbing for the tray launcher's preferences: the LocalSystem service that
//! runs TFSwarm unattended, starting a process elevated, and the per-user Run entry
//! that starts the tray at sign-in.
const std = @import("std");
const win32 = @import("win32.zig");

const HANDLE = win32.HANDLE;
const BOOL = win32.BOOL;
const W = std.unicode.utf8ToUtf16LeStringLiteral;

pub const SERVICE_STOPPED: u32 = 1;
pub const SERVICE_START_PENDING: u32 = 2;
pub const SERVICE_STOP_PENDING: u32 = 3;
pub const SERVICE_RUNNING: u32 = 4;
pub const SERVICE_CONTROL_STOP: u32 = 1;
pub const SERVICE_CONTROL_INTERROGATE: u32 = 4;
pub const SERVICE_CONTROL_SHUTDOWN: u32 = 5;
pub const SERVICE_ACCEPT_STOP: u32 = 1;
pub const SERVICE_ACCEPT_SHUTDOWN: u32 = 4;
pub const SERVICE_WIN32_OWN_PROCESS: u32 = 0x10;
const SC_MANAGER_CONNECT: u32 = 0x1;
const SC_MANAGER_CREATE_SERVICE: u32 = 0x2;
const SERVICE_CHANGE_CONFIG: u32 = 0x2;
const SERVICE_QUERY_STATUS: u32 = 0x4;
const SERVICE_START: u32 = 0x10;
const SERVICE_STOP: u32 = 0x20;
const DELETE: u32 = 0x10000;
const WRITE_DAC: u32 = 0x40000;
const SERVICE_AUTO_START: u32 = 2;
const SERVICE_ERROR_NORMAL: u32 = 1;
const SERVICE_CONFIG_DESCRIPTION: u32 = 1;
const SERVICE_CONFIG_FAILURE_ACTIONS: u32 = 2;
const SC_ACTION_RESTART: u32 = 1;
const DACL_SECURITY_INFORMATION: u32 = 4;
const ERROR_SERVICE_ALREADY_RUNNING: u32 = 1056;
const ERROR_SERVICE_NOT_ACTIVE: u32 = 1062;
const ERROR_CANCELLED: u32 = 1223;
const SEE_MASK_NOCLOSEPROCESS: u32 = 0x40;
const SEE_MASK_NOASYNC: u32 = 0x100;
const INFINITE: u32 = 0xFFFF_FFFF;
const TOKEN_QUERY: u32 = 0x8;
const TOKEN_USER_CLASS: c_int = 1;
const HKEY_CURRENT_USER: HANDLE = @ptrFromInt(0x80000001);
const KEY_QUERY_VALUE: u32 = 0x1;
const KEY_SET_VALUE: u32 = 0x2;
const REG_SZ: u32 = 1;

pub const ServiceStatus = extern struct {
    service_type: u32 = SERVICE_WIN32_OWN_PROCESS,
    current_state: u32 = SERVICE_STOPPED,
    controls_accepted: u32 = 0,
    win32_exit_code: u32 = 0,
    specific_exit_code: u32 = 0,
    check_point: u32 = 0,
    wait_hint: u32 = 0,
};

pub const ServiceMain = *const fn (u32, ?[*]?[*:0]u16) callconv(.winapi) void;
pub const Handler = *const fn (u32, u32, ?*anyopaque, ?*anyopaque) callconv(.winapi) u32;

pub const TableEntry = extern struct {
    name: ?[*:0]const u16,
    proc: ?ServiceMain,
};

const Description = extern struct {
    text: ?[*:0]const u16,
};

const Action = extern struct {
    kind: u32,
    delay_ms: u32,
};

const FailureActions = extern struct {
    reset_period_s: u32,
    reboot_msg: ?[*:0]const u16 = null,
    command: ?[*:0]const u16 = null,
    count: u32,
    actions: [*]const Action,
};

const ShellExecuteInfo = extern struct {
    size: u32 = @sizeOf(ShellExecuteInfo),
    mask: u32 = 0,
    hwnd: ?*anyopaque = null,
    verb: ?[*:0]const u16 = null,
    file: ?[*:0]const u16 = null,
    parameters: ?[*:0]const u16 = null,
    directory: ?[*:0]const u16 = null,
    show: c_int = 0,
    inst_app: ?HANDLE = null,
    id_list: ?*anyopaque = null,
    class: ?[*:0]const u16 = null,
    key_class: ?HANDLE = null,
    hot_key: u32 = 0,
    icon: ?HANDLE = null,
    process: ?HANDLE = null,
};

extern "advapi32" fn OpenSCManagerW(machine: ?[*:0]const u16, db: ?[*:0]const u16, access: u32) callconv(.winapi) ?HANDLE;
extern "advapi32" fn OpenServiceW(scm: HANDLE, name: [*:0]const u16, access: u32) callconv(.winapi) ?HANDLE;
extern "advapi32" fn CreateServiceW(scm: HANDLE, name: [*:0]const u16, display: [*:0]const u16, access: u32, kind: u32, start: u32, error_control: u32, path: [*:0]const u16, group: ?[*:0]const u16, tag: ?*u32, deps: ?[*:0]const u16, account: ?[*:0]const u16, password: ?[*:0]const u16) callconv(.winapi) ?HANDLE;
extern "advapi32" fn ChangeServiceConfig2W(service: HANDLE, level: u32, info: *const anyopaque) callconv(.winapi) BOOL;
extern "advapi32" fn StartServiceW(service: HANDLE, argc: u32, argv: ?[*]const [*:0]const u16) callconv(.winapi) BOOL;
extern "advapi32" fn ControlService(service: HANDLE, control: u32, status: *ServiceStatus) callconv(.winapi) BOOL;
extern "advapi32" fn QueryServiceStatus(service: HANDLE, status: *ServiceStatus) callconv(.winapi) BOOL;
extern "advapi32" fn DeleteService(service: HANDLE) callconv(.winapi) BOOL;
extern "advapi32" fn CloseServiceHandle(h: HANDLE) callconv(.winapi) BOOL;
extern "advapi32" fn SetServiceObjectSecurity(service: HANDLE, which: u32, sd: *anyopaque) callconv(.winapi) BOOL;
extern "advapi32" fn ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl: [*:0]const u16, revision: u32, sd: *?*anyopaque, size: ?*u32) callconv(.winapi) BOOL;
extern "advapi32" fn StartServiceCtrlDispatcherW(table: [*]const TableEntry) callconv(.winapi) BOOL;
extern "advapi32" fn RegisterServiceCtrlHandlerExW(name: [*:0]const u16, handler: Handler, context: ?*anyopaque) callconv(.winapi) ?HANDLE;
extern "advapi32" fn SetServiceStatus(handle: HANDLE, status: *const ServiceStatus) callconv(.winapi) BOOL;
extern "advapi32" fn OpenProcessToken(process: HANDLE, access: u32, token: *?HANDLE) callconv(.winapi) BOOL;
extern "advapi32" fn GetTokenInformation(token: HANDLE, class: c_int, info: ?*anyopaque, len: u32, ret: *u32) callconv(.winapi) BOOL;
extern "advapi32" fn ConvertSidToStringSidW(sid: *anyopaque, out: *?[*:0]u16) callconv(.winapi) BOOL;
extern "advapi32" fn RegCreateKeyExW(key: HANDLE, sub: [*:0]const u16, reserved: u32, class: ?[*:0]const u16, options: u32, access: u32, security: ?*anyopaque, out: *?HANDLE, disposition: ?*u32) callconv(.winapi) i32;
extern "advapi32" fn RegQueryValueExW(key: HANDLE, name: [*:0]const u16, reserved: ?*u32, kind: ?*u32, data: ?[*]u8, len: ?*u32) callconv(.winapi) i32;
extern "advapi32" fn RegSetValueExW(key: HANDLE, name: [*:0]const u16, reserved: u32, kind: u32, data: [*]const u8, len: u32) callconv(.winapi) i32;
extern "advapi32" fn RegDeleteValueW(key: HANDLE, name: [*:0]const u16) callconv(.winapi) i32;
extern "advapi32" fn RegCloseKey(key: HANDLE) callconv(.winapi) i32;
extern "kernel32" fn LocalFree(mem: ?*anyopaque) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn CreateEventW(attrs: ?*anyopaque, manual: BOOL, initial: BOOL, name: ?[*:0]const u16) callconv(.winapi) ?HANDLE;
extern "kernel32" fn SetEvent(event: HANDLE) callconv(.winapi) BOOL;
extern "kernel32" fn WaitForSingleObject(h: HANDLE, ms: u32) callconv(.winapi) u32;
extern "kernel32" fn GetExitCodeProcess(process: HANDLE, code: *u32) callconv(.winapi) BOOL;
extern "kernel32" fn SetEnvironmentVariableW(name: [*:0]const u16, value: ?[*:0]const u16) callconv(.winapi) BOOL;
extern "shell32" fn ShellExecuteExW(info: *ShellExecuteInfo) callconv(.winapi) BOOL;

pub const newEvent = CreateEventW;
pub const signal = SetEvent;
pub const wait = WaitForSingleObject;
pub const registerHandler = RegisterServiceCtrlHandlerExW;
pub const setStatus = SetServiceStatus;
pub const dispatch = StartServiceCtrlDispatcherW;
pub const setEnv = SetEnvironmentVariableW;

/// The service's state, or null when it is not installed.
pub fn state(name: [*:0]const u16) ?u32
{
    const scm = OpenSCManagerW(null, null, SC_MANAGER_CONNECT) orelse return null;
    defer _ = CloseServiceHandle(scm);
    const svc = OpenServiceW(scm, name, SERVICE_QUERY_STATUS) orelse return null;
    defer _ = CloseServiceHandle(svc);
    var st: ServiceStatus = .{};
    if (QueryServiceStatus(svc, &st) == 0)
    {
        return null;
    }
    return st.current_state;
}

pub fn installed(name: [*:0]const u16) bool
{
    return state(name) != null;
}

/// Starts the service; the installer lets the user who installed it do this without admin.
pub fn start(name: [*:0]const u16) !void
{
    const scm = OpenSCManagerW(null, null, SC_MANAGER_CONNECT) orelse return error.NoServiceManager;
    defer _ = CloseServiceHandle(scm);
    const svc = OpenServiceW(scm, name, SERVICE_START) orelse return error.AccessDenied;
    defer _ = CloseServiceHandle(svc);
    if (StartServiceW(svc, 0, null) == 0 and win32.GetLastError() != ERROR_SERVICE_ALREADY_RUNNING)
    {
        return error.StartFailed;
    }
}

/// Stops the service and waits up to `wait_ms` for it to stop.
pub fn stop(name: [*:0]const u16, wait_ms: u32) !void
{
    const scm = OpenSCManagerW(null, null, SC_MANAGER_CONNECT) orelse return error.NoServiceManager;
    defer _ = CloseServiceHandle(scm);
    const svc = OpenServiceW(scm, name, SERVICE_STOP | SERVICE_QUERY_STATUS) orelse return error.AccessDenied;
    defer _ = CloseServiceHandle(svc);
    return stopOpen(svc, wait_ms);
}

fn stopOpen(svc: HANDLE, wait_ms: u32) !void
{
    var st: ServiceStatus = .{};
    if (ControlService(svc, SERVICE_CONTROL_STOP, &st) == 0 and win32.GetLastError() != ERROR_SERVICE_NOT_ACTIVE)
    {
        return error.StopFailed;
    }
    var waited: u32 = 0;
    while (waited < wait_ms) : (waited += 250)
    {
        if (QueryServiceStatus(svc, &st) == 0 or st.current_state == SERVICE_STOPPED)
        {
            return;
        }
        win32.Sleep(250);
    }
    return error.StopTimedOut;
}

/// Installs and starts the service as LocalSystem; needs admin. `user_sid` may start and stop it.
pub fn install(a: std.mem.Allocator, name: [*:0]const u16, display: [*:0]const u16, command: [*:0]const u16, user_sid: []const u8) !void
{
    const scm = OpenSCManagerW(null, null, SC_MANAGER_CONNECT | SC_MANAGER_CREATE_SERVICE) orelse return error.AccessDenied;
    defer _ = CloseServiceHandle(scm);
    const svc = CreateServiceW(scm, name, display, SERVICE_CHANGE_CONFIG | SERVICE_START | SERVICE_QUERY_STATUS | WRITE_DAC, SERVICE_WIN32_OWN_PROCESS, SERVICE_AUTO_START, SERVICE_ERROR_NORMAL, command, null, null, null, null, null) orelse return error.CreateFailed;
    defer _ = CloseServiceHandle(svc);
    const desc: Description = .{ .text = W("Runs the TFSwarm dashboard or node agent from startup, whether or not anyone is signed in. Untick \"Run unattended\" in the TFSwarm icon to remove it.") };
    _ = ChangeServiceConfig2W(svc, SERVICE_CONFIG_DESCRIPTION, &desc);
    const actions = [_]Action{ .{ .kind = SC_ACTION_RESTART, .delay_ms = 10_000 }, .{ .kind = SC_ACTION_RESTART, .delay_ms = 60_000 }, .{ .kind = SC_ACTION_RESTART, .delay_ms = 300_000 } };
    const failure: FailureActions = .{ .reset_period_s = 24 * 60 * 60, .count = actions.len, .actions = &actions };
    _ = ChangeServiceConfig2W(svc, SERVICE_CONFIG_FAILURE_ACTIONS, &failure);
    // System and admins in full; anyone may read its state; the installing user may also start and stop it.
    const sddl = try std.fmt.allocPrint(a, "D:(A;;CCLCSWRPWPDTLOCRRC;;;SY)(A;;CCDCLCSWRPWPDTLOCRSDRCWDWO;;;BA)(A;;CCLCSWLOCRRC;;;IU)(A;;CCLCSWLOCRRC;;;SU)(A;;CCLCSWRPWPDTLOCRRC;;;{s})", .{user_sid});
    const sddl_w = try std.unicode.utf8ToUtf16LeAllocZ(a, sddl);
    var sd: ?*anyopaque = null;
    if (ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl_w, 1, &sd, null) != 0)
    {
        defer _ = LocalFree(sd);
        _ = SetServiceObjectSecurity(svc, DACL_SECURITY_INFORMATION, sd.?);
    }
    if (StartServiceW(svc, 0, null) == 0 and win32.GetLastError() != ERROR_SERVICE_ALREADY_RUNNING)
    {
        return error.StartFailed;
    }
}

/// Stops and removes the service; needs admin. Fine when it is not installed.
pub fn uninstall(name: [*:0]const u16) !void
{
    const scm = OpenSCManagerW(null, null, SC_MANAGER_CONNECT) orelse return error.AccessDenied;
    defer _ = CloseServiceHandle(scm);
    const svc = OpenServiceW(scm, name, SERVICE_STOP | SERVICE_QUERY_STATUS | DELETE) orelse
    {
        if (state(name) == null)
        {
            return;
        }
        return error.AccessDenied;
    };
    defer _ = CloseServiceHandle(svc);
    stopOpen(svc, 30_000) catch {};
    if (DeleteService(svc) == 0)
    {
        return error.DeleteFailed;
    }
}

/// Runs `exe` with `params` after the user approves it in Windows' admin prompt, and waits for its exit code.
pub fn runElevated(exe: [*:0]const u16, params: [*:0]const u16) !u32
{
    var info: ShellExecuteInfo = .{ .mask = SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC, .verb = W("runas"), .file = exe, .parameters = params };
    if (ShellExecuteExW(&info) == 0)
    {
        return if (win32.GetLastError() == ERROR_CANCELLED) error.Cancelled else error.ElevationFailed;
    }
    const p = info.process orelse return error.ElevationFailed;
    defer _ = win32.CloseHandle(p);
    _ = WaitForSingleObject(p, INFINITE);
    var code: u32 = 1;
    _ = GetExitCodeProcess(p, &code);
    return code;
}

/// This process's user, as an SID string such as S-1-5-21-...
pub fn userSid(a: std.mem.Allocator) ![]const u8
{
    var token: ?HANDLE = null;
    if (OpenProcessToken(win32.GetCurrentProcess(), TOKEN_QUERY, &token) == 0)
    {
        return error.NoToken;
    }
    defer _ = win32.CloseHandle(token.?);
    var buf: [256]u8 align(8) = undefined;
    var len: u32 = 0;
    if (GetTokenInformation(token.?, TOKEN_USER_CLASS, &buf, buf.len, &len) == 0)
    {
        return error.NoToken;
    }
    // TOKEN_USER starts with the SID's pointer.
    const sid: *anyopaque = @as(*const *anyopaque, @ptrCast(&buf)).*;
    var text: ?[*:0]u16 = null;
    if (ConvertSidToStringSidW(sid, &text) == 0)
    {
        return error.NoToken;
    }
    defer _ = LocalFree(text);
    return std.unicode.utf16LeToUtf8Alloc(a, std.mem.sliceTo(text.?, 0));
}

/// The Run key's value `name`, or null when it is not set.
pub fn runValue(a: std.mem.Allocator, key_path: [*:0]const u16, name: [*:0]const u16) ?[]const u8
{
    var key: ?HANDLE = null;
    if (RegCreateKeyExW(HKEY_CURRENT_USER, key_path, 0, null, 0, KEY_QUERY_VALUE, null, &key, null) != 0)
    {
        return null;
    }
    defer _ = RegCloseKey(key.?);
    var buf: [2048]u16 = undefined;
    var len: u32 = @sizeOf(@TypeOf(buf));
    var kind: u32 = 0;
    if (RegQueryValueExW(key.?, name, null, &kind, @ptrCast(&buf), &len) != 0 or kind != REG_SZ)
    {
        return null;
    }
    const n = std.mem.indexOfScalar(u16, buf[0 .. len / 2], 0) orelse len / 2;
    return std.unicode.utf16LeToUtf8Alloc(a, buf[0..n]) catch null;
}

/// Sets the value, or deletes it when `command` is null.
pub fn setRunValue(key_path: [*:0]const u16, name: [*:0]const u16, command: ?[:0]const u16) !void
{
    var key: ?HANDLE = null;
    if (RegCreateKeyExW(HKEY_CURRENT_USER, key_path, 0, null, 0, KEY_SET_VALUE, null, &key, null) != 0)
    {
        return error.RegistryFailed;
    }
    defer _ = RegCloseKey(key.?);
    if (command) |c|
    {
        const bytes = std.mem.sliceAsBytes(c[0 .. c.len + 1]);
        if (RegSetValueExW(key.?, name, 0, REG_SZ, bytes.ptr, @intCast(bytes.len)) != 0)
        {
            return error.RegistryFailed;
        }
        return;
    }
    const err = RegDeleteValueW(key.?, name);
    if (err != 0 and err != 2)
    {
        return error.RegistryFailed;
    }
}
