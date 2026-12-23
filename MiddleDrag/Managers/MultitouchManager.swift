import AppKit
import CoreGraphics
import Foundation
import os

/// Temporary diagnostics for the zoom bug. Logs only when something changes. Read with:
/// log show --last 10m --predicate 'category == "zoomdebug"'
private enum ZoomDebug {
    private static let logger = Logger(subsystem: "com.middledrag.MiddleDrag", category: "zoomdebug")
    private static let last = OSAllocatedUnfairLock(initialState: [String: String]())

    static func log(_ message: String) {
        // .notice is kept on disk, so it can be read after the test
        logger.notice("\(message, privacy: .public)")
    }

    /// Logs only if `key` differs from the previous call for this `topic`
    static func change(_ topic: String, _ key: String, _ detail: @autoclosure () -> String = "") {
        let changed = last.withLock { seen -> Bool in
            if seen[topic] == key { return false }
            seen[topic] = key
            return true
        }
        if changed { log("\(topic) \(key) \(detail())") }
    }

    /// Whether macOS thinks the middle button is held down
    static var middleHeld: Bool {
        CGEventSource.buttonState(.combinedSessionState, button: .center)
    }
}

/// Main manager that coordinates multitouch monitoring and gesture recognition
/// Thread-safety: Uses internal gestureQueue for synchronization of touch processing
public final class MultitouchManager: @unchecked Sendable {

    // MARK: - Constants

    /// Delay after stopping before restarting devices during wake-from-sleep.
    /// This allows the MultitouchSupport framework's internal thread (mt_ThreadedMTEntry)
    /// to fully complete cleanup before we start new devices.
    static let restartCleanupDelay: TimeInterval = 1.0

    /// Minimum delay between restart operations to prevent race conditions.
    /// When multiple restart triggers occur in rapid succession (e.g., rapid connectivity
    /// changes wifi ↔ none), we debounce them by waiting at least this long after the
    /// last restart completed. This prevents overlapping restart attempts that can expose
    /// race conditions in the MultitouchSupport framework's internal thread.
    static let minimumRestartInterval: TimeInterval = 2.5

    /// Initial interval between polling attempts when no multitouch device is found at launch.
    /// This handles Bluetooth trackpads that connect after login (common during boot).
    /// 3 seconds is a good balance between responsiveness and low overhead.
    static let devicePollingInterval: TimeInterval = 3.0

    /// Maximum interval between polling attempts after exponential backoff.
    /// Caps at 30 seconds to avoid excessive resource usage while still checking.
    static let maxDevicePollingInterval: TimeInterval = 30.0

    /// Maximum total polling duration before giving up (5 minutes).
    /// If no device connects within this window, polling stops and the user
    /// can manually re-enable via the menu bar.
    static let maxPollingDuration: TimeInterval = 300.0

    // MARK: - Properties

    /// Current gesture configuration
    var configuration = GestureConfiguration()

    /// Whether gesture recognition is enabled
    private(set) var isEnabled = false

    /// Whether monitoring is active
    public private(set) var isMonitoring = false

    /// Whether currently in a three-finger gesture (used for event suppression)
    private(set) var isInThreeFingerGesture = false

    /// Whether actively dragging (more restrictive than isInThreeFingerGesture)
    /// Currently unused for suppression but tracks the drag state precisely
    private(set) var isActivelyDragging = false

    // Timestamp when gesture ended (for delayed event suppression)
    private var gestureEndTime: Double = 0
    // Whether the last gesture that ended was actually active (not cancelled)
    private var lastGestureWasActive: Bool = false
    // Whether current gesture should pass through to system (e.g., title bar drag)
    // Set at gesture start and checked in all delegate methods
    private var shouldPassThroughCurrentGesture: Bool = false
    
    // Whether the force-click conversion (event tap) already performed a middle click
    // recently. When a physical trackpad click occurs with 3 fingers, the force-click
    // path fires performClick() immediately. If the user keeps their fingers on the
    // trackpad, the gesture recognizer may fire a tap as well — potentially across
    // gesture boundaries (the click release can cause brief finger instability that
    // ends and restarts the gesture). A timestamp survives these gesture restarts
    // and naturally expires so subsequent intentional taps still work.
    // Protected by forceClickLock: written from processEvent (event tap thread),
    // read from gestureRecognizerDidTap (gesture queue / main dispatch).
    private let forceClickLock = NSLock()
    private var _lastForceClickTime: TimeInterval = 0
    private var lastForceClickTime: TimeInterval {
        get { forceClickLock.withLock { _lastForceClickTime } }
        set { forceClickLock.withLock { _lastForceClickTime = newValue } }
    }
    private let forceClickDeduplicationWindow: TimeInterval = 0.5  // 500ms

    // Core components
    private let gestureRecognizer = GestureRecognizer()
    private let mouseGenerator = MouseEventGenerator()
    private var deviceMonitor: TouchDeviceProviding?

    // Factory for creating device monitors (injectable for testing)
    private let deviceProviderFactory: () -> TouchDeviceProviding

    // Factory for setting up event tap (injectable for testing)
    // Returns true if setup succeeded, false otherwise
    private var eventTapSetupFactory: (() -> Bool)!

    // Event tap for suppressing system-generated clicks during gestures
    private var eventTap: CFMachPort?
    private var runLoopSource: CFRunLoopSource?

    // Sleep/wake observers for reinitializing after system wake
    private var sleepObserver: NSObjectProtocol?
    private var wakeObserver: NSObjectProtocol?

    // Work item for debouncing restarts
    private var restartWorkItem: DispatchWorkItem?

    // Restart synchronization to prevent race conditions from rapid foreground/background toggling
    private let restartLock = NSLock()
    private var isRestartInProgress = false
    private var lastRestartCompletedTime: TimeInterval = 0

    // Device polling for late-connecting devices (e.g., Bluetooth trackpads at login)
    private var devicePollingTimer: DispatchSourceTimer?
    /// Current polling interval — increases with exponential backoff.
    /// Internal access for testability.
    internal var currentPollingInterval: TimeInterval = 0
    /// When polling started — used to enforce maxPollingDuration timeout.
    /// Internal access for testability.
    internal var pollingStartTime: TimeInterval = 0
    /// Whether we are actively polling for multitouch device connections.
    /// This is true when start() was called but no devices were found, so we're
    /// periodically checking for devices that may connect later (e.g., Bluetooth trackpad at boot).
    public private(set) var isPollingForDevices = false

    // Processing queue
    private let gestureQueue = DispatchQueue(label: "com.middledrag.gesture", qos: .userInteractive)

    // Thread-safe finger count tracking
    private let fingerCountLock = NSLock()
    private var _currentFingerCount: Int = 0
    internal var currentFingerCount: Int {
        get {
            fingerCountLock.lock()
            defer { fingerCountLock.unlock() }
            return _currentFingerCount
        }
        set {
            fingerCountLock.lock()
            defer { fingerCountLock.unlock() }
            _currentFingerCount = newValue
        }
    }

    // MARK: - Initialization

    /// Shared production instance
    /// Note: Initialized once at app startup, accessed from main thread and gesture queue
    public static let shared = MultitouchManager()

    /// Initialize with optional factories for dependency injection
    /// - Parameters:
    ///   - deviceProviderFactory: Factory that creates TouchDeviceProviding instances.
    ///                            Defaults to creating real DeviceMonitor for production.
    ///   - eventTapSetup: Factory that sets up the event tap. Returns true on success.
    ///                    Defaults to real setupEventTap() for production.
    init(
        deviceProviderFactory: (() -> TouchDeviceProviding)? = nil,
        eventTapSetup: (() -> Bool)? = nil
    ) {
        self.deviceProviderFactory = deviceProviderFactory ?? { unsafe DeviceMonitor() }
        gestureRecognizer.delegate = self

        // Set up event tap factory after self is available
        if let customSetup = eventTapSetup {
            // Use provided mock for testing
            self.eventTapSetupFactory = customSetup
        } else {
            // Use real setupEventTap for production - capture self weakly
            self.eventTapSetupFactory = { [weak self] in
                self?.setupEventTap() ?? false
            }
        }
    }

    // MARK: - Public Interface

    /// Start monitoring for gestures
    public func start() {
        guard !isMonitoring && !isPollingForDevices else { return }

        applyConfiguration()
        ZoomDebug.log(
            "start relift=\(configuration.allowReliftDuringDrag) scrollDelay=\(scrollDelaySeconds)")
        let eventTapSuccess = eventTapSetupFactory()

        if !eventTapSuccess {
            Log.error("Failed to start: could not create event tap", category: .device)
            return
        }

        deviceMonitor = deviceProviderFactory()
        unsafe deviceMonitor?.delegate = self

        guard deviceMonitor?.start() == true else {
            Log.warning(
                "No compatible multitouch hardware detected. Will poll for device connections.",
                category: .device)
            deviceMonitor?.stop()
            deviceMonitor = nil
            teardownEventTap()
            isMonitoring = false
            isEnabled = false

            // Start polling for late-connecting devices (e.g., Bluetooth trackpad at boot).
            // Also register wake observers so polling resumes after sleep.
            addSleepWakeObservers()
            startDevicePolling()
            return
        }

        addSleepWakeObservers()

        isMonitoring = true
        isEnabled = true
    }

    /// Stop monitoring
    public func stop() {
        // Stop device polling if active
        stopDevicePolling()

        // Clear restart state and cancel any pending restart work item.
        // This must be done under lock to prevent data races with restart().
        restartLock.lock()
        restartWorkItem?.cancel()
        restartWorkItem = nil
        isRestartInProgress = false
        lastRestartCompletedTime = 0
        restartLock.unlock()

        // If not monitoring AND no wake observer (normal stopped state), just return
        // We must proceed if either isMonitoring OR wakeObserver exists (meaning we might be in restart delay)
        guard isMonitoring || wakeObserver != nil else { return }

        removeSleepWakeObservers()

        internalStop()
        isEnabled = false
    }

    /// Restart monitoring (used after sleep/wake)
    public func restart() {
        // Allow restart if either:
        // 1. wakeObserver exists (normal production case after successful start, or polling state)
        // 2. isMonitoring is true (for test scenarios where event tap setup may fail)
        // Using wakeObserver allows retry after failed restart (when isMonitoring=false)
        // because internalStop() sets isMonitoring=false before setupEventTap() runs
        guard wakeObserver != nil || isMonitoring else { return }

        // Stop device polling if active — restart will re-evaluate device availability
        stopDevicePolling()

        // Prevent concurrent restart operations - this is critical to avoid race conditions
        // when rapid foreground/background toggling triggers multiple restart() calls.
        // The MultitouchSupport framework's internal thread can crash (EXC_BREAKPOINT) if
        // we attempt overlapping stop/start cycles.
        restartLock.lock()

        // If a restart is already in progress, just let it complete
        if isRestartInProgress {
            Log.debug("Restart already in progress, skipping duplicate request", category: .device)
            restartLock.unlock()
            return
        }

        // Check if we're restarting too quickly after a previous restart
        let now = CACurrentMediaTime()
        let timeSinceLastRestart = now - lastRestartCompletedTime
        if lastRestartCompletedTime > 0 && timeSinceLastRestart < Self.minimumRestartInterval {
            Log.debug(unsafe "Restart throttled: \(String(format: "%.3f", timeSinceLastRestart))s since last restart", category: .device)
            // Schedule a delayed restart instead
            restartWorkItem?.cancel()
            let remainingDelay = Self.minimumRestartInterval - timeSinceLastRestart
            let workItem = DispatchWorkItem { [weak self] in
                self?.restart()
            }
            restartWorkItem = workItem
            restartLock.unlock()
            DispatchQueue.main.asyncAfter(deadline: .now() + remainingDelay, execute: workItem)
            return
        }

        isRestartInProgress = true

        // Cancel any pending restart work item while still holding the lock.
        // This prevents data races with stop() which also accesses restartWorkItem.
        restartWorkItem?.cancel()
        restartWorkItem = nil
        restartLock.unlock()

        Log.info("Restarting multitouch monitoring", category: .device)

        // Store current state
        let wasEnabled = isEnabled

        // Stop without removing sleep/wake observers
        internalStop()

        // IMPORTANT: Delay before restarting to allow the MultitouchSupport
        // framework's internal thread (mt_ThreadedMTEntry) to fully complete cleanup.
        // Without this delay, there's a race condition where the framework thread
        // may still be releasing resources when we try to start new devices,
        // causing CFRelease(NULL) crashes or EXC_BREAKPOINT exceptions.

        let workItem = DispatchWorkItem { [weak self] in
            self?.performRestart(wasEnabled: wasEnabled)
        }

        // Store work item under lock to prevent data races
        restartLock.lock()
        restartWorkItem = workItem
        restartLock.unlock()

        // Use async dispatch to avoid blocking the main thread during wake.
        DispatchQueue.main.asyncAfter(
            deadline: .now() + Self.restartCleanupDelay, execute: workItem)
    }

    /// Performs the actual restart after the cleanup delay
    func performRestart(wasEnabled: Bool) {
        // Verify we should still restart (manager may have been stopped during delay)
        guard wakeObserver != nil else {
            markRestartComplete()
            return
        }

        applyConfiguration()
        let eventTapSuccess = eventTapSetupFactory()

        if !eventTapSuccess {
            Log.error("Failed to restart: could not create event tap", category: .device)
            isMonitoring = false
            isEnabled = false
            removeSleepWakeObservers()
            markRestartComplete()
            return
        }

        deviceMonitor = deviceProviderFactory()
        unsafe deviceMonitor?.delegate = self

        guard deviceMonitor?.start() == true else {
            Log.warning(
                "Restart: no compatible multitouch hardware detected. Will poll for device connections.",
                category: .device)
            deviceMonitor?.stop()
            deviceMonitor = nil
            teardownEventTap()
            isMonitoring = false
            isEnabled = false
            // Start polling instead of giving up — device may reconnect shortly after wake
            startDevicePolling()
            markRestartComplete()
            return
        }

        isMonitoring = true
        isEnabled = wasEnabled
        markRestartComplete()
        Log.info("Multitouch monitoring restarted successfully", category: .device)
    }

    /// Mark the restart operation as complete and record the completion time
    private func markRestartComplete() {
        restartLock.lock()
        isRestartInProgress = false
        lastRestartCompletedTime = CACurrentMediaTime()
        restartLock.unlock()
    }

    // MARK: - Device Polling

    /// Start polling for multitouch device connections.
    /// Called when start() or performRestart() finds no devices — typically during boot
    /// when a Bluetooth Magic Trackpad hasn't connected yet.
    private func startDevicePolling() {
        guard !isPollingForDevices else { return }

        isPollingForDevices = true
        currentPollingInterval = Self.devicePollingInterval
        pollingStartTime = CACurrentMediaTime()
        Log.info(
            "Starting device polling (initial interval: \(Self.devicePollingInterval)s, max duration: \(Self.maxPollingDuration)s)",
            category: .device)

        scheduleNextPoll()
    }

    /// Stop device polling.
    /// Called when devices are found, when stop() is called, or when restart() begins.
    private func stopDevicePolling() {
        guard isPollingForDevices else { return }

        cancelPollingTimer()
        isPollingForDevices = false
        currentPollingInterval = 0
        pollingStartTime = 0
        Log.debug("Device polling stopped", category: .device)
    }

    /// Cancel the polling timer without resetting backoff state.
    /// Used when pausing polling during a connection attempt so that if it fails,
    /// resumeDevicePolling() can continue with the correct interval and elapsed time.
    private func cancelPollingTimer() {
        devicePollingTimer?.cancel()
        devicePollingTimer = nil
    }

    /// Schedule the next poll with exponential backoff.
    private func scheduleNextPoll() {
        devicePollingTimer?.cancel()

        let timer = DispatchSource.makeTimerSource(queue: .main)
        timer.schedule(deadline: .now() + currentPollingInterval)
        timer.setEventHandler { [weak self] in
            self?.pollForDevices()
        }
        timer.resume()
        devicePollingTimer = timer
    }

    /// Resume polling after a failed connection attempt, preserving backoff state.
    /// Unlike startDevicePolling(), this doesn't reset the interval or start time.
    /// Internal access for testability.
    internal func resumeDevicePolling() {
        isPollingForDevices = true
        currentPollingInterval = min(currentPollingInterval * 2, Self.maxDevicePollingInterval)
        Log.debug(
            unsafe "Resuming device polling (next in \(String(format: "%.0f", currentPollingInterval))s)",
            category: .device)
        scheduleNextPoll()
    }

    /// Check if any multitouch devices are now available.
    /// Called periodically by the polling timer with exponential backoff.
    /// Internal access for testability.
    internal func pollForDevices() {
        guard isPollingForDevices else {
            stopDevicePolling()
            return
        }

        // Check if we've exceeded the maximum polling duration
        let elapsed = CACurrentMediaTime() - pollingStartTime
        if elapsed >= Self.maxPollingDuration {
            Log.info(
                "Device polling timed out after \(Int(elapsed))s — no multitouch device found. "
                    + "User can re-enable from menu bar.",
                category: .device)
            stopDevicePolling()
            // Notify UI so it can show the timed-out state
            NotificationCenter.default.post(name: .middleDragPollingTimedOut, object: nil)
            return
        }

        // Quick check using the framework's device list
        guard let deviceList = MTDeviceCreateList(),
              CFArrayGetCount(deviceList) > 0
        else {
            Log.debug(
                unsafe "Device poll: no multitouch devices found yet (next in \(String(format: "%.0f", currentPollingInterval))s)",
                category: .device)
            // Exponential backoff: double the interval, capped at max
            currentPollingInterval = min(currentPollingInterval * 2, Self.maxDevicePollingInterval)
            scheduleNextPoll()
            return
        }

        Log.info(
            "Device poll: multitouch device(s) detected, attempting connection...",
            category: .device)
        // Pause the timer but preserve backoff state — if connection fails,
        // resumeDevicePolling() needs the current interval and start time intact.
        cancelPollingTimer()

        attemptDeviceConnection()
    }

    /// Attempt to connect to a detected multitouch device.
    /// Called by pollForDevices() after MTDeviceCreateList confirms a device exists.
    /// On failure, resumes polling with backoff. On success, transitions to monitoring.
    /// Internal access for testability — allows tests to exercise connection logic
    /// without depending on real hardware via MTDeviceCreateList.
    internal func attemptDeviceConnection() {
        applyConfiguration()
        let eventTapSuccess = eventTapSetupFactory()

        guard eventTapSuccess else {
            Log.error("Device poll: could not create event tap", category: .device)
            // Resume polling — event tap failure may be transient.
            // Use resumeDevicePolling to preserve backoff state.
            resumeDevicePolling()
            return
        }

        deviceMonitor = deviceProviderFactory()
        unsafe deviceMonitor?.delegate = self

        guard deviceMonitor?.start() == true else {
            Log.warning(
                "Device poll: device detected but could not start monitoring, resuming polling",
                category: .device)
            deviceMonitor?.stop()
            deviceMonitor = nil
            teardownEventTap()
            resumeDevicePolling()
            return
        }

        // Success! Monitoring is now active.
        isMonitoring = true
        isEnabled = true
        isPollingForDevices = false
        currentPollingInterval = 0
        pollingStartTime = 0
        Log.info("Multitouch monitoring started after device connection", category: .device)

        // Notify UI so menu bar icon updates from disabled → enabled
        NotificationCenter.default.post(name: .middleDragDeviceConnected, object: nil)
    }

    /// Internal stop without removing sleep/wake observers
    private func internalStop() {
        mouseGenerator.cancelDrag()
        gestureRecognizer.reset()

        // Reset gesture state flags
        isActivelyDragging = false
        isInThreeFingerGesture = false
        currentFingerCount = 0  // Reset finger count on stop
        lastGestureWasActive = false
        gestureEndTime = 0
        lastForceClickTime = 0

        deviceMonitor?.stop()
        deviceMonitor = nil

        teardownEventTap()

        isMonitoring = false
    }

    // MARK: - Sleep/Wake Handling

    private func addSleepWakeObservers() {
        guard sleepObserver == nil, wakeObserver == nil else { return }

        sleepObserver = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.willSleepNotification,
            object: nil,
            queue: .main
        ) { _ in
            Log.info("System going to sleep", category: .device)
        }

        wakeObserver = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didWakeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Log.info("System woke from sleep, restarting monitoring", category: .device)
            self?.restart()
        }
    }

    private func removeSleepWakeObservers() {
        if let observer = sleepObserver {
            NSWorkspace.shared.notificationCenter.removeObserver(observer)
            sleepObserver = nil
        }
        if let observer = wakeObserver {
            NSWorkspace.shared.notificationCenter.removeObserver(observer)
            wakeObserver = nil
        }
    }

    /// Toggle enabled state
    func toggleEnabled() {
        // If we're polling for devices, treat toggle as "stop trying"
        if isPollingForDevices {
            stopDevicePolling()
            removeSleepWakeObservers()
            isEnabled = false
            return
        }

        // If user is trying to enable while not monitoring,
        // attempt to start monitoring. This handles the case where the app launched
        // before a Bluetooth trackpad connected and the user manually tries to enable.
        if !isEnabled && !isMonitoring {
            start()
            return
        }

        isEnabled.toggle()

        if !isEnabled {
            mouseGenerator.cancelDrag()
            gestureRecognizer.reset()
            currentFingerCount = 0  // Reset finger count when disabled
            lastGestureWasActive = false
            gestureEndTime = 0
            lastForceClickTime = 0
        }
    }

    /// Update configuration
    public func updateConfiguration(_ config: GestureConfiguration) {
        configuration = config
        applyConfiguration()
    }
    
    /// Force release any stuck middle-drag state
    /// This can be called manually by the user (e.g., from menu bar) if they notice
    /// the middle button is stuck. It sends a MIDDLE_UP event regardless of current state.
    func forceReleaseStuckDrag() {
        // Dispatch to main thread to avoid data races with gesture state updates
        // which are also dispatched to main thread (see GestureRecognizerDelegate methods)
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            
            Log.info("Force releasing stuck drag (user triggered)", category: .gesture)
            
            // Reset all internal state
            self.isActivelyDragging = false
            self.isInThreeFingerGesture = false
            self.gestureEndTime = CACurrentMediaTime()
            self.lastGestureWasActive = false
            
            // Force send MIDDLE_UP unconditionally
            // Unlike cancelDrag(), this always sends UP even if internal state is already false
            self.mouseGenerator.forceMiddleMouseUp()
            
            // Also reset the gesture recognizer to ensure clean state
            self.gestureRecognizer.reset()
        }
    }

    // MARK: - Event Tap

    @discardableResult
    private func setupEventTap() -> Bool {
        // Build event mask for mouse events to intercept
        // We ONLY intercept mouse events - NOT gesture events
        // Intercepting gesture events (even just registering for them) causes
        // macOS to freeze when doing 4-finger Mission Control swipes
        var eventMask: CGEventMask = 0
        eventMask |= (1 << CGEventType.leftMouseDown.rawValue)
        eventMask |= (1 << CGEventType.leftMouseUp.rawValue)
        eventMask |= (1 << CGEventType.leftMouseDragged.rawValue)
        eventMask |= (1 << CGEventType.rightMouseDown.rawValue)
        eventMask |= (1 << CGEventType.rightMouseUp.rawValue)
        eventMask |= (1 << CGEventType.rightMouseDragged.rawValue)
        eventMask |= (1 << CGEventType.otherMouseDown.rawValue)
        eventMask |= (1 << CGEventType.otherMouseUp.rawValue)
        eventMask |= (1 << CGEventType.otherMouseDragged.rawValue)
        // Scroll events, so a three finger drag can't also zoom (not a gesture event)
        eventMask |= (1 << CGEventType.scrollWheel.rawValue)

        // NOTE: We intentionally do NOT intercept gesture events (29-32)
        // Doing so causes Mission Control and other system gestures to freeze

        let refcon = unsafe Unmanaged.passUnretained(self).toOpaque()

        guard
            let tap = unsafe CGEvent.tapCreate(
                tap: .cgSessionEventTap,
                place: .headInsertEventTap,
                options: .defaultTap,
                eventsOfInterest: eventMask,
                callback: { (proxy, type, event, refcon) -> Unmanaged<CGEvent>? in
                    guard let refcon = unsafe refcon else {
                        return unsafe Unmanaged.passUnretained(event)
                    }
                    let manager = unsafe Unmanaged<MultitouchManager>.fromOpaque(refcon)
                        .takeUnretainedValue()
                    return unsafe manager.handleEventTapCallback(
                        proxy: proxy, type: type, event: event)
                },
                userInfo: unsafe refcon
            )
        else {
            Log.warning("Could not create event tap", category: .device)
            return false
        }

        eventTap = tap
        runLoopSource = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)

        if let source = runLoopSource {
            // Explicitly use main run loop to match where state updates are dispatched
            CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        }

        CGEvent.tapEnable(tap: tap, enable: true)
        return true
    }

    private func teardownEventTap() {
        if let tap = eventTap {
            CGEvent.tapEnable(tap: tap, enable: false)
            CFMachPortInvalidate(tap)
        }

        if let source = runLoopSource {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), source, .commonModes)
        }

        eventTap = nil
        runLoopSource = nil
    }

    private func handleEventTapCallback(
        proxy: CGEventTapProxy,
        type: CGEventType,
        event: CGEvent
    ) -> Unmanaged<CGEvent>? {
        return unsafe processEvent(event, type: type)
    }

    /// Internal method for processing events to allow unit testing
    internal func processEvent(
        _ event: CGEvent,
        type: CGEventType
    ) -> Unmanaged<CGEvent>? {

        // Re-enable tap if it was disabled
        if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
            if let tap = eventTap {
                CGEvent.tapEnable(tap: tap, enable: true)
            }
            return unsafe Unmanaged.passUnretained(event)
        }

        if type == .scrollWheel {
            return unsafe filterScroll(event)
        }

        let buttonNumber = event.getIntegerValueField(.mouseEventButtonNumber)

        let now = CACurrentMediaTime()
        let timeSinceGestureEnd = now - gestureEndTime

        // Allow our own middle mouse events through
        let isMiddleButton = buttonNumber == 2
        let isLeftButton = buttonNumber == 0

        // Identification of our own events using Magic Number (0x4D44 = 'MD')
        // We tagging events in MouseEventGenerator with this value
        let userData = event.getIntegerValueField(.eventSourceUserData)
        let isOurEvent = userData == 0x4D44

        // Check if modifier key is required and currently held
        // This ensures we only suppress events when a valid gesture is actually active
        let modifierFlags = CGEventSource.flagsState(.hidSystemState)
        let modifierKeyHeld: Bool
        if configuration.requireModifierKey {
            switch configuration.modifierKeyType {
            case .shift:
                modifierKeyHeld = modifierFlags.contains(.maskShift)
            case .control:
                modifierKeyHeld = modifierFlags.contains(.maskControl)
            case .option:
                modifierKeyHeld = modifierFlags.contains(.maskAlternate)
            case .command:
                modifierKeyHeld = modifierFlags.contains(.maskCommand)
            }
        } else {
            modifierKeyHeld = true  // No modifier required, so always "held"
        }

        // Only consider gesture active if:
        // 1. We're actually in a three-finger gesture (flag set by delegate callbacks)
        // 2. AND modifier key requirement is met (if required)
        // We use isInThreeFingerGesture and isActivelyDragging instead of checking
        // fingerCountSafe or gestureRecognizer.state directly, because those flags
        // are only set when a valid gesture actually starts (respecting modifier keys)
        let gestureActive = modifierKeyHeld && (isInThreeFingerGesture || isActivelyDragging)

        if isMiddleButton && isOurEvent {
            return unsafe Unmanaged.passUnretained(event)
        }

        // Force click support: convert left clicks to middle clicks when 3+ fingers are on trackpad
        // This works based on raw finger count, not gesture activation state, so force clicks
        // work even when gestures are cancelled (e.g., modifier key not held)
        // However, don't perform force clicks during an active drag to avoid interference
        // Also skip if we're passing through to system (e.g., title bar drag)
        let hasThreeOrMoreFingers = currentFingerCount >= 3
        if hasThreeOrMoreFingers && isLeftButton && !isOurEvent && !isActivelyDragging && !shouldPassThroughCurrentGesture {
            // Check event type - we want to handle both down and up
            if type == .leftMouseDown || type == .leftMouseUp {
                // Perform middle click instead
                if type == .leftMouseDown {
                    lastForceClickTime = CACurrentMediaTime()
                    mouseGenerator.performClick()
                }
                // Suppress the original left click
                return nil
            }
        }

        // Suppress left/right events during gesture or shortly after
        // Only suppress after gesture end if the last gesture was actually active (not cancelled)
        let shouldSuppress = gestureActive || (timeSinceGestureEnd < 0.15 && lastGestureWasActive)

        if shouldSuppress && !isMiddleButton {
            return nil  // Suppress the event
        }

        return unsafe Unmanaged.passUnretained(event)
    }

    // MARK: - Scroll filtering

    /// Three fingers have been seen and not all of them have lifted yet
    private var scrollLocked = false
    private var fingersWereDown = false
    /// Momentum scrolling is ignored until this time
    private var scrollBlockedUntil: Double = 0
    private var heldScrolls: [CGEvent] = []
    /// Bumped when held scrolls are thrown away, so their timers do nothing
    private var scrollGeneration = 0

    /// Every trackpad scroll step is delayed by this much, to give a third finger time to land.
    /// Change without rebuilding: defaults write com.middledrag.MiddleDrag scrollDelay -float 0.05
    private let scrollDelaySeconds =
        UserDefaults.standard.object(forKey: "scrollDelay") == nil
        ? 0.07 : UserDefaults.standard.double(forKey: "scrollDelay")
    /// Stops macOS bunching our timers while the app sits in the background (App Nap)
    private let scrollActivity = ProcessInfo.processInfo.beginActivity(
        options: [.userInitiatedAllowingIdleSystemSleep, .latencyCritical],
        reason: "Passing trackpad scroll events on time")

    /// When the pad went back down to two fingers after a three finger gesture
    private var twoFingersSince: Double?
    /// Two fingers must stay this long to count as "I want to zoom now"
    private let unlockSeconds = 0.2
    private let momentumSeconds = 0.5

    private func noteFingersForScroll(_ count: Int) {
        defer {
            ZoomDebug.change(
                "lock", "locked=\(scrollLocked)",
                "fingers=\(count) dragging=\(isActivelyDragging) middleHeld=\(ZoomDebug.middleHeld)")
        }
        if count == 0 {
            if scrollLocked {
                scrollBlockedUntil = CACurrentMediaTime() + momentumSeconds
            }
            scrollLocked = false
            fingersWereDown = false
            return
        }
        if !fingersWereDown {
            fingersWereDown = true
            scrollBlockedUntil = 0  // a new touch may scroll again
        }
        // Back to two fingers and staying there: allow zooming again.
        // Lifting all fingers one after another is quicker than this, so it stays blocked.
        let stillDragging = configuration.allowReliftDuringDrag && isActivelyDragging
        if scrollLocked && count == 2 && !stillDragging {
            let now = CACurrentMediaTime()
            if let since = twoFingersSince {
                if now - since >= unlockSeconds {
                    scrollLocked = false
                }
            } else {
                twoFingersSince = now
            }
        } else {
            twoFingersSince = nil
        }
        if count == 3 {
            scrollLocked = true
            dropHeldScrolls()  // the two finger start was not a real scroll
        }
    }

    private var scrollIsBlocked: Bool {
        scrollLocked || CACurrentMediaTime() < scrollBlockedUntil
    }

    /// One line per trackpad scroll step, to see whether holding steps makes them uneven
    private func logScroll(_ direction: String, _ event: CGEvent, extra: String = "") {
        ZoomDebug.log(
            "\(direction) t=\(Int(CACurrentMediaTime() * 1000)) src=\(event.timestamp) "
                + "dy=\(event.getIntegerValueField(.scrollWheelEventPointDeltaAxis1)) "
                + "dx=\(event.getIntegerValueField(.scrollWheelEventPointDeltaAxis2)) "
                + "phase=\(event.getIntegerValueField(.scrollWheelEventScrollPhase)) "
                + "momentum=\(event.getIntegerValueField(.scrollWheelEventMomentumPhase)) \(extra)")
    }

    private func filterScroll(_ event: CGEvent) -> Unmanaged<CGEvent>? {
        if event.getIntegerValueField(.eventSourceUserData) != 0x4D44
            && event.getIntegerValueField(.scrollWheelEventIsContinuous) != 0
        {
            logScroll("scrollIn", event)
            if sawThreeFingers { systemIsScrolling = true }
        }
        // Our own replayed events, and real mouse wheels, pass untouched
        if !isEnabled
            || event.getIntegerValueField(.eventSourceUserData) == 0x4D44
            || event.getIntegerValueField(.scrollWheelEventIsContinuous) == 0
            || (scrollDelaySeconds <= 0 && !scrollIsBlocked)
        {
            if event.getIntegerValueField(.eventSourceUserData) != 0x4D44 {
                ZoomDebug.change(
                    "scroll", "untouched",
                    "enabled=\(isEnabled) continuous=\(event.getIntegerValueField(.scrollWheelEventIsContinuous))")
            }
            if isEnabled && event.getIntegerValueField(.eventSourceUserData) != 0x4D44
                && event.getIntegerValueField(.scrollWheelEventIsContinuous) != 0
            {
                invertZoomIfWanted(event)
            }
            return unsafe Unmanaged.passUnretained(event)
        }

        if scrollIsBlocked {
            ZoomDebug.change(
                "scroll", "dropped",
                "locked=\(scrollLocked) fingers=\(currentFingerCount) middleHeld=\(ZoomDebug.middleHeld)")
            dropHeldScrolls()
            return nil
        }
        ZoomDebug.change(
            "scroll", "held",
            "fingers=\(currentFingerCount) middleHeld=\(ZoomDebug.middleHeld)")

        // Delay each step by the same amount, so the spacing between steps is unchanged
        guard let copy = event.copy() else {
            return unsafe Unmanaged.passUnretained(event)
        }
        heldScrolls.append(copy)
        let generation = scrollGeneration
        let arrived = CACurrentMediaTime()
        DispatchQueue.main.asyncAfter(deadline: .now() + scrollDelaySeconds) { [weak self] in
            self?.releaseNextScroll(generation, arrived: arrived)
        }
        return nil
    }

    private func dropHeldScrolls() {
        ZoomDebug.change("replay", "stopped")
        heldScrolls.removeAll()
        scrollGeneration += 1
    }

    /// No third finger arrived in time, so this was a normal scroll: send it on
    private func releaseNextScroll(_ generation: Int, arrived: Double) {
        guard generation == scrollGeneration, !heldScrolls.isEmpty else { return }
        let event = heldScrolls.removeFirst()
        guard !scrollIsBlocked else { return }
        ZoomDebug.change("replay", "posting", "middleHeld=\(ZoomDebug.middleHeld)")
        event.setIntegerValueField(.eventSourceUserData, value: 0x4D44)
        invertZoomIfWanted(event)
        event.post(tap: .cgSessionEventTap)
        logScroll("scrollOut", event, extra: "held=\(Int((CACurrentMediaTime() - arrived) * 1000))")
    }

    // MARK: - Zoom workaround and invert (RuneLite only)

    // With macOS three finger drag on, macOS often sends no scroll after a finger is
    // lifted until every finger is up. In that case we make the scroll from finger movement.

    private var sawThreeFingers = false
    /// macOS is scrolling by itself during this two finger stretch, so we must not add to it
    private var systemIsScrolling = false
    private var lastZoomY: Float?
    private var zoomTravel: Float = 0
    private var zoomRemainder: Double = 0
    /// Movement (fraction of trackpad height) before we step in, giving macOS time to scroll first
    private let zoomStartTravel: Float = 0.015

    private var runeLiteIsFrontmost: Bool {
        NSWorkspace.shared.frontmostApplication?.bundleIdentifier?.hasPrefix("net.runelite") == true
    }

    /// defaults write com.middledrag.MiddleDrag invertZoom -bool true
    private var zoomIsInverted: Bool {
        UserDefaults.standard.bool(forKey: "invertZoom") && runeLiteIsFrontmost
    }

    private func invertZoomIfWanted(_ event: CGEvent) {
        guard zoomIsInverted else { return }
        let line = event.getIntegerValueField(.scrollWheelEventDeltaAxis1)
        let fixed = event.getDoubleValueField(.scrollWheelEventFixedPtDeltaAxis1)
        let point = event.getIntegerValueField(.scrollWheelEventPointDeltaAxis1)
        // Order matters: setting the line delta overwrites the other two
        event.setIntegerValueField(.scrollWheelEventDeltaAxis1, value: -line)
        event.setDoubleValueField(.scrollWheelEventFixedPtDeltaAxis1, value: -fixed)
        event.setIntegerValueField(.scrollWheelEventPointDeltaAxis1, value: -point)
    }

    /// `heights` holds the vertical position of each finger actually touching
    private func noteTouchesForZoom(_ heights: [Float]) {
        if heights.count >= 3 { sawThreeFingers = true }
        if heights.isEmpty { sawThreeFingers = false }
        guard sawThreeFingers, heights.count == 2 else {
            systemIsScrolling = false
            lastZoomY = nil
            zoomTravel = 0
            zoomRemainder = 0
            return
        }
        let y = (heights[0] + heights[1]) / 2
        defer { lastZoomY = y }
        // While still locked, only remember the position
        guard let last = lastZoomY, !scrollIsBlocked, !systemIsScrolling, runeLiteIsFrontmost
        else { return }

        let movement = y - last
        zoomTravel += abs(movement)
        guard zoomTravel >= zoomStartTravel else { return }

        // Match the direction macOS would use
        let natural =
            UserDefaults.standard.object(forKey: "com.apple.swipescrolldirection") as? Bool ?? true
        // Pixels for a full trackpad height: defaults write ... zoomScale -float 800
        let stored = UserDefaults.standard.double(forKey: "zoomScale")
        let scale = stored > 0 ? stored : 600
        zoomRemainder += Double(natural ? -movement : movement) * scale
        let pixels = Int32(zoomRemainder.rounded(.towardZero))
        guard pixels != 0 else { return }
        zoomRemainder -= Double(pixels)

        guard
            let event = CGEvent(
                scrollWheelEvent2Source: nil, units: .pixel, wheelCount: 1,
                wheel1: pixels, wheel2: 0, wheel3: 0)
        else { return }
        event.setIntegerValueField(.scrollWheelEventIsContinuous, value: 1)
        event.setIntegerValueField(.eventSourceUserData, value: 0x4D44)
        invertZoomIfWanted(event)
        event.post(tap: .cgSessionEventTap)
        ZoomDebug.log(
            "synth dy=\(pixels) leftHeld=\(CGEventSource.buttonState(.combinedSessionState, button: .left))")
    }

    // MARK: - Private Methods

    private func applyConfiguration() {
        gestureRecognizer.configuration = configuration
        mouseGenerator.smoothingFactor = configuration.smoothingFactor
        mouseGenerator.minimumMovementThreshold = CGFloat(configuration.minimumMovementThreshold)
    }

    /// Thread-safe check if cursor is over desktop (no window underneath)
    /// - Returns: true if cursor is over desktop, false if over a window
    /// - Note: WindowHelper uses AppKit APIs (NSEvent.mouseLocation, NSScreen.main)
    ///         which must be called from the main thread
    private func shouldSkipGestureForDesktop() -> Bool {
        guard configuration.ignoreDesktop else { return false }

        if Thread.isMainThread {
            return MainActor.assumeIsolated { WindowHelper.isCursorOverDesktop() }
        } else {
            return DispatchQueue.main.sync {
                MainActor.assumeIsolated { WindowHelper.isCursorOverDesktop() }
            }
        }
    }

    /// Thread-safe check if cursor is over a window's title bar
    /// - Returns: true if cursor is in title bar, false otherwise
    /// - Note: Uses thread-safe CGEvent APIs, can be called from any thread
    private func shouldSkipGestureForTitleBar() -> Bool {
        guard configuration.passThroughTitleBar else { return false }

        let titleBarHeight = configuration.titleBarHeight
        // Use thread-safe version that doesn't require main thread
        return WindowHelper.isCursorInTitleBarThreadSafe(titleBarHeight: titleBarHeight)
    }
}

// MARK: - DeviceMonitorDelegate

extension MultitouchManager: DeviceMonitorDelegate {
    /// Every contact the trackpad reports, including ones the gesture recognizer ignores.
    /// State 3 and 4 are fingers it counts.
    private func logTouches(_ touches: UnsafeMutableRawPointer, count: Int) {
        var states: [String] = []
        var details: [String] = []
        for i in 0..<count {
            let touch = unsafe touches.assumingMemoryBound(to: MTTouch.self)[i]
            let position = touch.normalizedVector.position
            states.append("\(touch.state)")
            details.append(
                unsafe String(
                    format: "(x %.2f y %.2f size %.2f)", position.x, position.y, touch.zTotal))
        }
        ZoomDebug.change(
            "touch", "count=\(count) states=\(states.joined(separator: ","))",
            details.joined(separator: " "))
    }

    func deviceMonitor(
        _ monitor: DeviceMonitor,
        didReceiveTouches touches: UnsafeMutableRawPointer,
        count: Int32,
        timestamp: Double
    ) {
        guard isEnabled else { return }

        logTouches(touches, count: Int(count))

        // Scroll filter state lives on the main thread, where the event tap runs
        let fingersForScroll = Int(count)
        var heights: [Float] = []
        for i in 0..<fingersForScroll {
            let touch = unsafe touches.assumingMemoryBound(to: MTTouch.self)[i]
            if touch.state == 3 || touch.state == 4 {
                heights.append(touch.normalizedVector.position.y)
            }
        }
        DispatchQueue.main.async { [weak self, heights] in
            self?.noteFingersForScroll(fingersForScroll)
            self?.noteTouchesForZoom(heights)
        }

        // Update safe finger count immediately
        currentFingerCount = Int(count)

        // Capture modifier flags before dispatching to gesture queue
        // Note: This callback runs on a framework-managed background thread, not main thread
        // CGEventSource.flagsState is thread-safe and can be called from any thread
        let modifierFlags = CGEventSource.flagsState(.hidSystemState)

        // The touches pointer is only valid for the duration of this callback.
        // Copy touch data into a Data value — Swift manages its lifetime automatically,
        // eliminating the use-after-free / double-free risk of manual raw pointer
        // allocation that can occur when rapid sleep/wake cycles cause concurrent
        // restart() calls while async closures are still queued on gestureQueue.
        let touchCount = Int(count)
        let touchData: Data?
        if touchCount > 0 {
            let byteCount = touchCount * MemoryLayout<MTTouch>.stride
            touchData = unsafe Data(bytes: touches, count: byteCount)
        } else {
            touchData = nil
        }

        gestureQueue.async { [weak self] in
            if let data = touchData {
                unsafe data.withUnsafeBytes { rawBuffer in
                    guard let baseAddress = rawBuffer.baseAddress else { return }
                    let buffer = unsafe UnsafeMutableRawPointer(mutating: baseAddress)
                    unsafe self?.gestureRecognizer.processTouches(
                        buffer, count: touchCount, timestamp: timestamp, modifierFlags: modifierFlags)
                }
            } else {
                // Zero touches — still notify so gesture recognizer can end via stableFrameCount
                unsafe self?.gestureRecognizer.processTouches(
                    UnsafeMutableRawPointer(bitPattern: 1)!,
                    count: 0,
                    timestamp: timestamp,
                    modifierFlags: modifierFlags)
            }
        }
    }
}

// MARK: - GestureRecognizerDelegate

extension MultitouchManager: GestureRecognizerDelegate {
    // NOTE: State updates are dispatched async to main thread for thread safety.
    // There's a brief window (~1 frame) where events could pass through before
    // suppression activates. Using DispatchQueue.main.sync would eliminate this
    // but could cause UI blocking on the gesture processing queue. The current
    // approach trades minimal event leakage for responsiveness.

    func gestureRecognizerDidStart(_ recognizer: GestureRecognizer, at position: MTPoint) {
        ZoomDebug.log("gesture start fingers=\(currentFingerCount)")
        // Check title bar passthrough at gesture START to decide if we should handle this gesture
        // This must happen before setting isInThreeFingerGesture to allow system to handle it
        if shouldSkipGestureForTitleBar() {
            Log.debug("gestureRecognizerDidStart: Title bar detected - passing through to system", category: .gesture)
            shouldPassThroughCurrentGesture = true
            // Don't set isInThreeFingerGesture - let system handle the gesture
            return
        }
        
        shouldPassThroughCurrentGesture = false
        Log.debug("gestureRecognizerDidStart: Normal gesture - handling ourselves", category: .gesture)
        DispatchQueue.main.async { [weak self] in
            self?.isInThreeFingerGesture = true
        }
    }

    func gestureRecognizerDidTap(_ recognizer: GestureRecognizer) {
        ZoomDebug.log("gesture tap fingers=\(currentFingerCount)")
        // Skip if this gesture is being passed through to system (e.g., title bar drag)
        if shouldPassThroughCurrentGesture {
            shouldPassThroughCurrentGesture = false
            return
        }
        
        // Skip if a force-click (physical trackpad click with 3 fingers) recently
        // performed a middle click. Without this, the user gets a double click:
        // one from the force-click conversion in processEvent, and another from
        // this tap detection when they lift their fingers. Uses a timestamp rather
        // than a boolean flag because the click release can cause brief finger
        // instability that ends and restarts the gesture (resetting per-gesture state).
        let timeSinceForceClick = CACurrentMediaTime() - lastForceClickTime
        if timeSinceForceClick < forceClickDeduplicationWindow {
            // Still reset gesture state
            DispatchQueue.main.async { [weak self] in
                self?.isInThreeFingerGesture = false
                self?.isActivelyDragging = false
                self?.gestureEndTime = CACurrentMediaTime()
                self?.lastGestureWasActive = true  // Force click was active
            }
            return
        }
        
        // Check if tap to click is enabled
        guard configuration.tapToClickEnabled else {
            // Reset state even if tap is disabled
            DispatchQueue.main.async { [weak self] in
                self?.isInThreeFingerGesture = false
                self?.gestureEndTime = CACurrentMediaTime()
                self?.lastGestureWasActive = false  // Tap was disabled, so not active
            }
            return
        }

        // Check if cursor is over desktop when ignoreDesktop is enabled
        // Note: This check happens BEFORE the window size filter. If both features are enabled,
        //       ignoreDesktop takes precedence - gestures over desktop are blocked regardless
        //       of window size filter settings. This prevents the behavioral inconsistency where
        //       windowAtCursorMeetsMinimumSize would return true for desktop (no window found).
        if shouldSkipGestureForDesktop() {
            // Cursor is over desktop - skip tap
            DispatchQueue.main.async { [weak self] in
                self?.isInThreeFingerGesture = false
                self?.gestureEndTime = CACurrentMediaTime()
                self?.lastGestureWasActive = false
            }
            return
        }

        // Check window size filter before performing tap
        // Note: WindowHelper uses AppKit APIs (NSEvent.mouseLocation, NSScreen.main)
        // which must be called from the main thread
        let shouldPerformTap: Bool
        if configuration.minimumWindowSizeFilterEnabled {
            let minWidth = configuration.minimumWindowWidth
            let minHeight = configuration.minimumWindowHeight
            // Avoid deadlock: call directly if already on main thread, otherwise sync
            if Thread.isMainThread {
                shouldPerformTap = MainActor.assumeIsolated {
                    WindowHelper.windowAtCursorMeetsMinimumSize(minWidth: minWidth, minHeight: minHeight)
                }
            } else {
                shouldPerformTap = DispatchQueue.main.sync {
                    MainActor.assumeIsolated {
                        WindowHelper.windowAtCursorMeetsMinimumSize(minWidth: minWidth, minHeight: minHeight)
                    }
                }
            }
        } else {
            shouldPerformTap = true
        }

        // Always reset state regardless of whether tap is performed
        DispatchQueue.main.async { [weak self] in
            self?.isInThreeFingerGesture = false
            self?.isActivelyDragging = false  // Ensure drag state is cleared
            self?.gestureEndTime = CACurrentMediaTime()
            self?.lastGestureWasActive = shouldPerformTap  // Active only if tap was performed
        }

        // Cancel any active drag before performing click to prevent sticky window bug
        // This handles edge cases where a drag might have been started but not properly ended
        mouseGenerator.cancelDrag()

        // Only perform the click if window meets size requirements
        if shouldPerformTap {
            mouseGenerator.performClick()
        }
    }

    func gestureRecognizerDidBeginDragging(_ recognizer: GestureRecognizer) {
        ZoomDebug.log("gesture beginDrag fingers=\(currentFingerCount)")
        // Skip if this gesture is being passed through to system (e.g., title bar drag)
        if shouldPassThroughCurrentGesture {
            return  // Don't reset flag here - will be reset when gesture ends
        }
        
        guard configuration.middleDragEnabled else {
            // Reset state even if drag is disabled
            DispatchQueue.main.async { [weak self] in
                self?.isInThreeFingerGesture = false
                self?.gestureEndTime = CACurrentMediaTime()
                self?.lastGestureWasActive = false  // Drag was disabled, so not active
            }
            return
        }

        // Check if cursor is over desktop when ignoreDesktop is enabled
        // Note: This check happens BEFORE the window size filter. If both features are enabled,
        //       ignoreDesktop takes precedence - gestures over desktop are blocked regardless
        //       of window size filter settings. This prevents the behavioral inconsistency where
        //       windowAtCursorMeetsMinimumSize would return true for desktop (no window found).
        if shouldSkipGestureForDesktop() {
            // Cursor is over desktop - skip drag
            DispatchQueue.main.async { [weak self] in
                self?.isInThreeFingerGesture = false
                self?.gestureEndTime = CACurrentMediaTime()
                self?.lastGestureWasActive = false
            }
            return
        }

        // Check window size filter before starting drag
        // Note: WindowHelper uses AppKit APIs (NSEvent.mouseLocation, NSScreen.main)
        // which must be called from the main thread
        if configuration.minimumWindowSizeFilterEnabled {
            let minWidth = configuration.minimumWindowWidth
            let minHeight = configuration.minimumWindowHeight
            // Avoid deadlock: call directly if already on main thread, otherwise sync
            let meetsMinimumSize: Bool
            if Thread.isMainThread {
                meetsMinimumSize = MainActor.assumeIsolated {
                    WindowHelper.windowAtCursorMeetsMinimumSize(minWidth: minWidth, minHeight: minHeight)
                }
            } else {
                meetsMinimumSize = DispatchQueue.main.sync {
                    MainActor.assumeIsolated {
                        WindowHelper.windowAtCursorMeetsMinimumSize(minWidth: minWidth, minHeight: minHeight)
                    }
                }
            }
            if !meetsMinimumSize {
                // Window too small - skip drag
                DispatchQueue.main.async { [weak self] in
                    self?.isInThreeFingerGesture = false
                    self?.gestureEndTime = CACurrentMediaTime()
                    self?.lastGestureWasActive = false
                }
                return
            }
        }

        // Set state ONLY after all checks pass and drag will actually start
        DispatchQueue.main.async { [weak self] in
            self?.isActivelyDragging = true
        }

        let mouseLocation = MouseEventGenerator.currentMouseLocation
        mouseGenerator.startDrag(at: mouseLocation)
    }

    func gestureRecognizerDidUpdateDragging(_ recognizer: GestureRecognizer, with data: GestureData)
    {
        // Skip if this gesture is being passed through to system
        guard !shouldPassThroughCurrentGesture else { return }
        guard configuration.middleDragEnabled else { return }
        let delta = data.frameDelta(from: configuration)

        guard delta.x != 0 || delta.y != 0 else { return }
        ZoomDebug.change("orbit", "fingers=\(data.fingerCount)", "rawCount=\(currentFingerCount)")

        let baseScaleFactor: CGFloat = 1600.0 * CGFloat(configuration.sensitivity)
        // Use symmetric scaling for both axes - previous horizontal restrictions caused
        // glitchy and restricted movement by reducing horizontal by 65% and capping at 18px
        let scaledDeltaX = delta.x * baseScaleFactor
        let scaledDeltaY = -delta.y * baseScaleFactor  // Invert Y for natural movement

        mouseGenerator.updateDrag(deltaX: scaledDeltaX, deltaY: scaledDeltaY)
    }

    func gestureRecognizerDidEndDragging(_ recognizer: GestureRecognizer) {
        ZoomDebug.log("gesture endDrag fingers=\(currentFingerCount)")
        // Reset pass-through flag
        let wasPassingThrough = shouldPassThroughCurrentGesture
        shouldPassThroughCurrentGesture = false
        
        // If we were passing through, don't update our state or send events
        if wasPassingThrough {
            return
        }
        
        DispatchQueue.main.async { [weak self] in
            self?.isActivelyDragging = false
            self?.isInThreeFingerGesture = false
            self?.gestureEndTime = CACurrentMediaTime()
            self?.lastGestureWasActive = true  // Drag ended normally, was active
        }
        // Always call endDrag to ensure mouse generator state is cleaned up
        // even if middleDragEnabled was toggled off during an active drag
        mouseGenerator.endDrag()
    }

    func gestureRecognizerDidCancel(_ recognizer: GestureRecognizer) {
        ZoomDebug.log("gesture cancel fingers=\(currentFingerCount)")
        // Cancel from early state (e.g., possibleTap) - reset state
        shouldPassThroughCurrentGesture = false
        DispatchQueue.main.async { [weak self] in
            self?.isInThreeFingerGesture = false
            self?.gestureEndTime = CACurrentMediaTime()
            self?.lastGestureWasActive = false  // Gesture was cancelled, not active
        }
    }

    func gestureRecognizerDidCancelDragging(_ recognizer: GestureRecognizer) {
        ZoomDebug.log("gesture cancelDrag fingers=\(currentFingerCount)")
        // Cancel drag immediately - user added 4th finger for Mission Control
        shouldPassThroughCurrentGesture = false
        DispatchQueue.main.async { [weak self] in
            self?.isActivelyDragging = false
            self?.isInThreeFingerGesture = false
            self?.gestureEndTime = CACurrentMediaTime()
            self?.lastGestureWasActive = false  // Drag was cancelled, not active
        }
        mouseGenerator.cancelDrag()
    }
}
