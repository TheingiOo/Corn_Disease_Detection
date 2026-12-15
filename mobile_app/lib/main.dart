import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';

const _apiBaseUrl = String.fromEnvironment(
  'API_BASE_URL',
  defaultValue: 'http://10.0.2.2:8000',
);

void main() {
  runApp(const CanopyLensApp());
}

class CanopyLensApp extends StatelessWidget {
  const CanopyLensApp({super.key});

  @override
  Widget build(BuildContext context) {
    const green = Color(0xFF176B45);
    return MaterialApp(
      title: 'CanopyLens',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(seedColor: green),
        scaffoldBackgroundColor: const Color(0xFFF4F7F1),
      ),
      home: const DiseaseCheckPage(),
    );
  }
}

class DiseaseCheckPage extends StatefulWidget {
  const DiseaseCheckPage({super.key});

  @override
  State<DiseaseCheckPage> createState() => _DiseaseCheckPageState();
}

class _DiseaseCheckPageState extends State<DiseaseCheckPage> {
  final _picker = ImagePicker();
  final _acresController = TextEditingController(text: '1.00');
  XFile? _image;
  Map<String, dynamic>? _result;
  String? _error;
  bool _isLoading = false;
  String _selectedCultivar = 'CP-888 ပြောင်းမျိုး';

  @override
  void dispose() {
    _acresController.dispose();
    super.dispose();
  }

  Future<void> _pickImage(ImageSource source) async {
    try {
      final picked = await _picker.pickImage(
        source: source,
        imageQuality: 90,
        maxWidth: 1800,
      );
      if (!mounted || picked == null) return;
      setState(() {
        _image = picked;
        _result = null;
        _error = null;
      });
    } on Exception catch (error) {
      if (!mounted) return;
      setState(() => _error = 'ပုံရွေး၍မရပါ: $error');
    }
  }

  Future<void> _analyze() async {
    final acres = double.tryParse(_acresController.text.trim());
    if (_image == null) {
      setState(() => _error = 'စစ်ဆေးရန် ပြောင်းရွက်ပုံကို ရွေးပါ။');
      return;
    }
    if (acres == null || !acres.isFinite || acres <= 0 || acres > 100000) {
      setState(() => _error = 'စိုက်ဧကကို 0 ထက်ကြီးသော မှန်ကန်သည့်တန်ဖိုး ထည့်ပါ။');
      return;
    }

    setState(() {
      _isLoading = true;
      _error = null;
      _result = null;
    });

    try {
      final baseUrl = _apiBaseUrl.endsWith('/')
          ? _apiBaseUrl.substring(0, _apiBaseUrl.length - 1)
          : _apiBaseUrl;
      final request = http.MultipartRequest(
        'POST',
        Uri.parse('$baseUrl/predict'),
      )
        ..fields['acres'] = acres.toString()
        ..fields['cultivar'] = _selectedCultivar
        ..files.add(await http.MultipartFile.fromPath('image', _image!.path));

      final streamed = await request.send().timeout(
        const Duration(seconds: 90),
      );
      final response = await http.Response.fromStream(streamed);
      final decoded = jsonDecode(response.body);
      if (decoded is! Map<String, dynamic>) {
        throw const FormatException('API returned an unexpected response.');
      }
      if (response.statusCode < 200 || response.statusCode >= 300) {
        throw Exception(decoded['detail'] ?? 'Server error ${response.statusCode}');
      }
      if (!mounted) return;
      setState(() => _result = decoded);
    } on TimeoutException {
      if (mounted) setState(() => _error = 'ဆာဗာတုံ့ပြန်ချိန်ကျော်သွားပါသည်။ ထပ်မံကြိုးစားပါ။');
    } on SocketException {
      if (mounted) setState(() => _error = 'API ဆာဗာသို့ ချိတ်ဆက်မရပါ။ Internet နှင့် API URL ကို စစ်ဆေးပါ။');
    } on http.ClientException catch (error) {
      if (mounted) setState(() => _error = 'API ချိတ်ဆက်မှု အမှား: $error');
    } on FormatException catch (error) {
      if (mounted) setState(() => _error = 'ဆာဗာမှ မမှန်ကန်သောအဖြေ ရရှိပါသည်: $error');
    } on Exception catch (error) {
      if (mounted) setState(() => _error = 'စစ်ဆေးမှု မအောင်မြင်ပါ: $error');
    } finally {
      if (mounted) setState(() => _isLoading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('CanopyLens'),
        centerTitle: false,
        backgroundColor: Colors.transparent,
      ),
      body: SafeArea(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 960),
            child: ListView(
              padding: const EdgeInsets.fromLTRB(16, 8, 16, 32),
              children: [
                Text(
                  'ပြောင်းရောဂါ စစ်ဆေးခြင်း',
                  style: Theme.of(context).textTheme.headlineSmall?.copyWith(
                        fontWeight: FontWeight.w800,
                        color: const Color(0xFF183E2B),
                      ),
                ),
                const SizedBox(height: 6),
                Text(
                  'ပြောင်းရွက်ပုံတင်ပြီး AI ဖြင့် ရောဂါအမျိုးအစားကို စစ်ဆေးပါ။',
                  style: Theme.of(context).textTheme.bodyLarge,
                ),
                const SizedBox(height: 20),
                _buildInputCard(),
                if (_error != null) _buildError(_error!),
                if (_result != null) _buildResult(_result!),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildInputCard() {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(18),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            DropdownButtonFormField<String>(
              value: _selectedCultivar,
              decoration: const InputDecoration(
                labelText: 'ပြောင်းမျိုးအမည်',
                prefixIcon: Icon(Icons.spa_outlined),
                border: OutlineInputBorder(),
              ),
              items: const [
                DropdownMenuItem(value: 'CP-888 ပြောင်းမျိုး', child: Text('CP-888 ပြောင်းမျိုး')),
                DropdownMenuItem(value: 'Yezin Hybrid-10', child: Text('Yezin Hybrid-10')),
                DropdownMenuItem(value: 'NK-621', child: Text('NK-621')),
                DropdownMenuItem(value: 'Pioneer P4546', child: Text('Pioneer P4546')),
              ],
              onChanged: _isLoading
                  ? null
                  : (value) {
                      if (value != null) {
                        setState(() => _selectedCultivar = value);
                      }
                    },
            ),
            const SizedBox(height: 12),
            TextField(
              controller: _acresController,
              keyboardType: const TextInputType.numberWithOptions(decimal: true),
              decoration: const InputDecoration(
                labelText: 'စိုက်ဧက',
                helperText: 'ဆေးနှင့်ရေပမာဏ ခန့်မှန်းရန် ဧကထည့်ပါ။',
                prefixIcon: Icon(Icons.grass_outlined),
                border: OutlineInputBorder(),
              ),
            ),
            const SizedBox(height: 14),
            if (_image != null) ...[
              ClipRRect(
                borderRadius: BorderRadius.circular(14),
                child: Image.file(
                  File(_image!.path),
                  height: 230,
                  fit: BoxFit.cover,
                ),
              ),
              const SizedBox(height: 14),
            ],
            Row(
              children: [
                Expanded(
                  child: OutlinedButton.icon(
                    onPressed: _isLoading ? null : () => _pickImage(ImageSource.gallery),
                    icon: const Icon(Icons.photo_library_outlined),
                    label: const Text('ဓာတ်ပုံရွေးရန်'),
                  ),
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: OutlinedButton.icon(
                    onPressed: _isLoading ? null : () => _pickImage(ImageSource.camera),
                    icon: const Icon(Icons.camera_alt_outlined),
                    label: const Text('ဓာတ်ပုံရိုက်ရန်'),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 12),
            FilledButton.icon(
              onPressed: _isLoading ? null : _analyze,
              icon: _isLoading
                  ? const SizedBox(
                      width: 18,
                      height: 18,
                      child: CircularProgressIndicator(strokeWidth: 2),
                    )
                  : const Icon(Icons.search),
              label: Text(_isLoading ? 'စစ်ဆေးနေပါသည်…' : 'ရောဂါစစ်ဆေးရန်'),
              style: FilledButton.styleFrom(
                padding: const EdgeInsets.symmetric(vertical: 14),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildError(String message) {
    return Card(
      color: const Color(0xFFFFF0EE),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Icon(Icons.error_outline, color: Color(0xFFBA1A1A)),
            const SizedBox(width: 10),
            Expanded(child: Text(message)),
          ],
        ),
      ),
    );
  }

  Widget _buildResult(Map<String, dynamic> result) {
    final application = Map<String, dynamic>.from(result['application'] as Map);
    final organic = Map<String, dynamic>.from(result['organic'] as Map);
    final cultural = Map<String, dynamic>.from(result['cultural'] as Map);
    final guidance = Map<String, dynamic>.from(result['spray_guidance'] as Map);
    final confidence = (result['confidence'] as num).toDouble();
    final isHealthy = result['disease_key'] == 'Healthy';
    final diseaseColor = isHealthy
        ? const Color(0xFF176B45)
        : result['disease_key'] == 'Blight'
            ? const Color(0xFFBA1A1A)
            : const Color(0xFF7F2500);
    final products = result['sample_products'] as List<dynamic>? ?? const [];

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Card(
          child: Padding(
            padding: const EdgeInsets.all(18),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
                  decoration: BoxDecoration(
                    color: diseaseColor.withOpacity(0.12),
                    borderRadius: BorderRadius.circular(24),
                  ),
                  child: Text(
                    result['badge'] as String,
                    style: TextStyle(
                      color: diseaseColor,
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                ),
                const SizedBox(height: 12),
                Text(
                  result['display_name'] as String,
                  style: Theme.of(context).textTheme.titleLarge?.copyWith(
                        fontWeight: FontWeight.w800,
                      ),
                ),
                Text(
                  result['scientific_name'] as String,
                  style: const TextStyle(
                    color: Color(0xFF58635A),
                    fontStyle: FontStyle.italic,
                  ),
                ),
                Text('ပြောင်းမျိုး: ${result['cultivar']}'),
                const SizedBox(height: 12),
                Text(result['summary'] as String),
                const SizedBox(height: 16),
                Row(
                  children: [
                    const Icon(Icons.verified_outlined, size: 20),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text('AI ယုံကြည်မှု ${(confidence * 100).toStringAsFixed(1)}%'),
                    ),
                  ],
                ),
                const SizedBox(height: 8),
                LinearProgressIndicator(
                  value: confidence.clamp(0.0, 1.0).toDouble(),
                  minHeight: 8,
                  color: diseaseColor,
                  backgroundColor: diseaseColor.withOpacity(0.12),
                ),
              ],
            ),
          ),
        ),
        _buildApplicationCard(application),
        _buildBulletCard(
          'ဓာတုဆေး အသုံးပြုရန်',
          result['chemical_steps'] as List<dynamic>,
        ),
        if (products.isNotEmpty) _buildProducts(products),
        Card(
          child: ListTile(
            leading: const Icon(Icons.eco_outlined),
            title: const Text('ဇီဝ/သဘာဝနည်း ရွေးချယ်စရာ'),
            subtitle: Text('${organic['agent']}\n${organic['rate']}'),
            isThreeLine: true,
          ),
        ),
        _buildCulturalCard(cultural),
        _buildScheduleAndGuidance(guidance),
        Card(
          color: const Color(0xFFFFF7E5),
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Text(result['safety_note'] as String),
          ),
        ),
      ],
    );
  }

  Widget _buildApplicationCard(Map<String, dynamic> application) {
    final acres = (application['acres'] as num).toDouble();
    final hectares = (application['hectares'] as num).toDouble();
    final noSpray = application['no_spray'] as bool;
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(18),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'စိုက်ဧကအလိုက် ခန့်မှန်းချက်',
              style: Theme.of(context).textTheme.titleMedium?.copyWith(
                    fontWeight: FontWeight.w800,
                  ),
            ),
            const SizedBox(height: 12),
            Wrap(
              spacing: 10,
              runSpacing: 10,
              children: [
                _valueChip('စိုက်ဧက', '${acres.toStringAsFixed(2)} ဧက'),
                _valueChip('ဟက်တာ', '${hectares.toStringAsFixed(3)} ha'),
              ],
            ),
            const SizedBox(height: 12),
            if (noSpray)
              const Text('ရောဂါလက္ခဏာမတွေ့ပါ။ မှိုသတ်ဆေးဖျန်းရန် မလိုအပ်ပါ။')
            else ...[
              Text('ဓာတုဆေး: ${application['chemical_agent']}'),
              Text('ဆေးနှုန်း: ${application['chemical_rate']}'),
              const SizedBox(height: 6),
              Text(
                'ခန့်မှန်းလိုအပ်ချက်: ${(application['product_amount'] as num).toDouble().toStringAsFixed(2)} ${application['product_unit']}'
                '  •  ရေ ${(application['water_liters'] as num).toDouble().toStringAsFixed(0)} L',
                style: const TextStyle(fontWeight: FontWeight.w700),
              ),
              const SizedBox(height: 6),
              const Text(
                'ဤတွက်ချက်မှုသည် app နှုန်းထားကို အခြေခံထားသော ခန့်မှန်းချက်ဖြစ်သည်။',
                style: TextStyle(color: Color(0xFF58635A)),
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _valueChip(String title, String value) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 9),
      decoration: BoxDecoration(
        color: const Color(0xFFEEF5EF),
        borderRadius: BorderRadius.circular(12),
      ),
      child: Text('$title: $value'),
    );
  }

  Widget _buildBulletCard(String title, List<dynamic> items) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(18),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              title,
              style: Theme.of(context).textTheme.titleMedium?.copyWith(
                    fontWeight: FontWeight.w800,
                  ),
            ),
            const SizedBox(height: 8),
            ...items.map(
              (item) => Padding(
                padding: const EdgeInsets.only(top: 6),
                child: Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text('•  '),
                    Expanded(child: Text(item as String)),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildCulturalCard(Map<String, dynamic> cultural) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(18),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'စိုက်ပျိုးနည်းစနစ်',
              style: Theme.of(context).textTheme.titleMedium?.copyWith(
                    fontWeight: FontWeight.w800,
                  ),
            ),
            const SizedBox(height: 8),
            Text(cultural['action'] as String),
            const SizedBox(height: 6),
            Text(
              cultural['airflow'] as String,
              style: const TextStyle(fontWeight: FontWeight.w700),
            ),
            const SizedBox(height: 6),
            Text(cultural['description'] as String),
          ],
        ),
      ),
    );
  }

  Widget _buildProducts(List<dynamic> products) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(18),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'ဆေးနမူနာပုံများ',
              style: Theme.of(context).textTheme.titleMedium?.copyWith(
                    fontWeight: FontWeight.w800,
                  ),
            ),
            const SizedBox(height: 12),
            Wrap(
              spacing: 12,
              runSpacing: 12,
              children: products.map((entry) {
                final product = Map<String, dynamic>.from(entry as Map);
                final colorHex = (product['color'] as String).replaceFirst('#', '');
                final color = Color(int.parse('FF$colorHex', radix: 16));
                return SizedBox(
                  width: 160,
                  child: Column(
                    children: [
                      Container(
                        width: 108,
                        height: 118,
                        decoration: BoxDecoration(
                          color: color.withOpacity(0.12),
                          borderRadius: BorderRadius.circular(18),
                          border: Border.all(color: color.withOpacity(0.35)),
                        ),
                        child: Icon(
                          Icons.medication_outlined,
                          size: 56,
                          color: color,
                        ),
                      ),
                      const SizedBox(height: 8),
                      Text(
                        product['type'] as String,
                        textAlign: TextAlign.center,
                        style: const TextStyle(fontWeight: FontWeight.w700),
                      ),
                      Text(
                        product['name'] as String,
                        textAlign: TextAlign.center,
                        style: const TextStyle(fontSize: 12),
                      ),
                    ],
                  ),
                );
              }).toList(),
            ),
            const SizedBox(height: 10),
            const Text(
              'ပုံစံများသည် သရုပ်ပြနမူနာသာဖြစ်ပြီး တကယ့်ကုန်ပစ္စည်း သို့မဟုတ် ဆေးဘူးအညွှန်း မဟုတ်ပါ။',
              style: TextStyle(color: Color(0xFF58635A), fontSize: 12),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildScheduleAndGuidance(Map<String, dynamic> guidance) {
    final schedulePanel = Card(
      child: Padding(
        padding: const EdgeInsets.all(18),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'ဆေးဖျန်းရန် အချိန်ဇယား',
              style: Theme.of(context).textTheme.titleMedium?.copyWith(
                    fontWeight: FontWeight.w800,
                  ),
            ),
            const SizedBox(height: 12),
            if (guidance['best_time'] == null)
              const Text('ဆေးမဖျန်းပါနှင့်။ ၇ ရက်တစ်ကြိမ် စိုက်ခင်းကို စစ်ဆေးပါ။')
            else
              Text(guidance['best_time'] as String),
            const SizedBox(height: 12),
            Text(guidance['action'] as String),
            const SizedBox(height: 12),
            Text(
              'နောက်တစ်ကြိမ်: ${guidance['interval']}',
              style: const TextStyle(fontWeight: FontWeight.w700),
            ),
          ],
        ),
      ),
    );

    final guidancePanel = Card(
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 8),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 12, 16, 4),
              child: Text(
                'ဆေးဖျန်းစဉ် လိုက်နာရန်',
                style: Theme.of(context).textTheme.titleMedium?.copyWith(
                      fontWeight: FontWeight.w800,
                    ),
              ),
            ),
            _guidanceExpansion(
              '၁။ ဆေးမဖျန်းမီ ပြင်ဆင်ရန်',
              guidance['before'] as List<dynamic>,
            ),
            _guidanceExpansion(
              '၂။ ဆေးဖျန်းနေစဉ် လိုက်နာရန်',
              guidance['during'] as List<dynamic>,
            ),
            _guidanceExpansion(
              '၃။ ဆေးဖျန်းပြီးနောက် ဆောင်ရွက်ရန်',
              guidance['after'] as List<dynamic>,
            ),
          ],
        ),
      ),
    );

    return LayoutBuilder(
      builder: (context, constraints) {
        if (constraints.maxWidth >= 720) {
          return Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Expanded(child: schedulePanel),
              const SizedBox(width: 16),
              Expanded(child: guidancePanel),
            ],
          );
        }
        return Column(children: [schedulePanel, guidancePanel]);
      },
    );
  }

  Widget _guidanceExpansion(String title, List<dynamic> items) {
    return ExpansionTile(
      title: Text(title, style: const TextStyle(fontWeight: FontWeight.w700)),
      childrenPadding: const EdgeInsets.fromLTRB(16, 0, 16, 12),
      children: items
          .map(
            (item) => Padding(
              padding: const EdgeInsets.only(top: 6),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text('•  '),
                  Expanded(child: Text(item as String)),
                ],
              ),
            ),
          )
          .toList(),
    );
  }
}
