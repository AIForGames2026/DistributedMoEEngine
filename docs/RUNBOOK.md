# Operator runbook

How to keep a TFSwarm cluster running. To set one up, start with the [README](../README.md#get-started).

The **operator** is the machine that runs the dashboard. **Nodes** are the machines that join it.

## Where things are

| | Windows app | Linux, or run by hand |
|---|---|---|
| Settings and secrets | `%LOCALAPPDATA%\TFSwarm` | The folder you started it in |
| Operator's logs | `dashboard-logs` in that folder | `dashboard-logs` in that folder |
| Dashboard | Click the tray icon | `http://127.0.0.1:8080/` |

**Keep these files private:** `dashboard.token` (signs in to the dashboard), `node.secret` and `cluster.passphrase` (let machines join), `api.key` and `hf.token`.

### Ports

| Port | On | Must be reachable from |
|---|---|---|
| 8080 TCP | Operator | Wherever you open the dashboard or use the API |
| 47310 TCP and UDP | Operator | Every node |
| 47311 TCP | Operator | Every node (helps them download) |
| 47320 TCP and UDP | Nodes | The operator and other nodes (copying model pieces) |
| 47401 and up TCP | Nodes | The operator, while a model runs |
| 18080, 47330 TCP | Operator, nodes | Nothing: this machine only |

The dashboard uses plain HTTP and opens only to its own machine unless you change that. Keep it on a private network.

## Everyday jobs

| To | Do this |
|---|---|
| Start | Windows: start TFSwarm. Linux: `zig-out/bin/tfswarm dashboard --models ~/models` |
| Check it is up | Open `http://127.0.0.1:8080/health`; the Run page shows the model |
| Load or unload a model | Run page |
| Add a node | Start it, then approve it on the Nodes page |
| Remove a node | Unload the model, then forget the node on the Nodes page |
| Change which nodes hold a shared model | Run, Rebalance; it shows its progress |
| Update nodes | Nodes page, Update all. It sends the operator's build to nodes on the same platform and engine |
| Move the operator elsewhere | Nodes page, the new machine's menu, "Make it the operator" |
| Start at boot (Windows) | Tray icon, Preferences, "Run unattended" |
| Stop | Windows: tray icon, Quit. Linux: Ctrl+C. Either unloads the model |

### Update the operator

1. Unload the model.
2. Windows: tray icon, "Update to". From source: `git pull`, build again and restart.
3. Press "Update all" on the Nodes page.
4. Load the model and send it one message.

### Back up

Copy the settings folder while TFSwarm is stopped: it holds the secrets, approved nodes and, in `dashboard-logs/shares`, how models are split. A shared model's `.owners` file, in the models folder, belongs with it.

Chats are kept in each browser, not on the operator. Export them from the Chats menu.

### Change a leaked secret

| Leaked | Do this |
|---|---|
| Admin token | Stop the operator, delete `dashboard.token`, start it and sign in with the new one |
| Node secret | Stop the operator, delete `node.secret`, start it, then copy the new one to each node and restart them |
| Cluster passphrase | Set a new one in Settings, and forget any node you don't recognize on the Nodes page |

## When something is wrong

Look at the Run page's message first, then the Logs page, which reads every online machine's logs.

| What you see | Likely cause | Do this |
|---|---|---|
| A node never appears | It cannot reach port 47310, or has the wrong secret | Check the address, the firewall and `node.secret`; the node's log names the reason |
| A node is listed but can't be ticked | It is not approved, or is offline | Approve it on the Nodes page; check it is running |
| A model is not in the list | It is still being indexed, or is in another folder | Wait for indexing, or check the models folder in Settings |
| "Ran out of memory" on load | Too little free memory | Close other programs, lower the context, or tick more machines |
| The load asks to rebalance | The model is split across other machines | Accept, or tick the machines it was split across |
| The run failed after working | A machine left, or its engine stopped | The message names it; read its log, bring it back and load again |
| A rebalance stops and names a machine | That machine stopped answering | Check it is online, then rebalance again |
| A download or share stops | The network or disk space | Free space, then start the same one again |
| `/v1` answers 401 | An API key is set | Send it as a Bearer token; it is on the Settings page |
| `/v1` answers 429 | Too many requests are waiting | Try again shortly |
| `/v1` answers 503 | No model is loaded | Load one |
| "Port is in use" at start | Another copy is running, or a program has the port | Close it, or pass `--listen`, `--node-port` or `--router-port` |

**Still stuck:** restart the node, then the operator. Restarting unloads the model but loses no files.

**Reporting a problem:** note the build (hover over a node's on the Nodes page), what you did, and the logs from the operator and the node. Check the logs for addresses you want to keep private.
